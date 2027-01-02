# Technical Design: multimodal-session-attachments

> Grounded in approved design input `docs/multimodal_attachment_e2e_design.md` (captured at `intake/files/01-multimodal_attachment_e2e_design.md`).

## 1. Context & Background

The backend currently routes queries via `adaptive_router.py` / `LayaSystem1Router` into `LangGraphRAGAgent` (`handler/agent/langgraph_rag.py`) using `ChatQwenCompatible` (`utils/qwen_chat.py`). Two blockers prevent multimodal session attachments today:
1. `utils/qwen_chat.py:69` calls `extract_text_content(msg)` (`utils/llm_content.py:36-50`), which silently strips `{"type": "image_url", ...}` blocks.
2. There are no upload/storage/preview routes, no `session_attachments` table, and no `AttachmentReaderTool`.

Existing conventions to reuse:
- `api/conversations_v1_routes.py:13` mounts `APIRouter(prefix="/v1")` with `/conversations` (`X-Session-Id` == `X-Conversation-Id` in `api/chat_routes.py:131-132`).
- `api/auth.py:194-203` populates `AuthUser.tenant_id` from `tenant_id` / `org_id` JWT claims (often `None` in demo Keycloak mode).
- `conversation/v2_models.py` initializes tables via `ensure_v2_schema` / `metadata.create_all`.
- `handler/trace.py` provides `emit_trace` and `status_for_trace_frame` on the SSE channel, separate from OpenTelemetry/Langfuse (`RAGTracer`).

## 2. System Architecture & Component Interaction

```mermaid
flowchart LR
    UI["Frontend UI (Paste / Drop / Pick)"] --> Check["Client Check (MIME, <=10MB img / <=20MB doc, Compress + Strip EXIF)"]
    Check -->|"Paste >= 4KB"| Fold["Pasted-Text Chip (pasted-snippet.txt)"]
    Fold --> Check
    Check --> Up["POST /v1/conversations/{id}/attachments"]

    Up --> MinIO["MinIO (S3-compatible, Bucket Lifecycle Backstop)"]
    Up --> PG["PostgreSQL: session_attachments (metadata + extracted_text)"]

    UI --> Stream["POST /chat/stream (+attachment_ids)"]
    Stream --> Gate{"Has active attachments? (request U conversation)"}
    Gate -->|"No"| Legacy["Existing Router (Laya / adaptive_router)"]
    Gate -->|"Yes (default: chat)"| Chat["Direct Multimodal Chat (Skip KB Retrieve)"]
    Gate -->|"Yes + KB/SOP intent"| Hybrid["Existing KB Retrieve + Attachment Context"]

    Chat --> Tool["AttachmentReaderTool (TOC / text / vision)"]
    Hybrid --> Tool
    Tool --> VLM["ChatQwenCompatible (llm.vision_model or main model)"]
    VLM --> Out["Stream SSE + Show Reasoning + Langfuse (metadata only)"]
    Legacy --> Out
```

Three lightweight backend components:
1. **MinIO (`AttachmentStorage`)**: Single transport path `Upload -> MinIO -> AttachmentReaderTool -> VLM`. No inline Base64 in `/chat/stream`. Authenticated backend `/preview` streaming proxy (browser never connects directly to MinIO).
2. **PostgreSQL (`session_attachments`)**: Metadata + optional `extracted_text`, scoped per `(user_id, conversation_id)`, lazy expiry via `expires_at`.
3. **Built-in `AttachmentReaderTool`**: Under `handler/tools/`, reusing `BaseTool.is_enabled()` and `emit_trace`. Explicit args, TOC-first, server-context-only identity.

## 3. Interface Contracts & Data Models

### 3.1 REST Endpoints (`prefix="/v1"`)

| Method | Path | Purpose |
| --- | --- | --- |
| `POST` | `/v1/conversations/{conversation_id}/attachments` | Multipart upload. Auto-creates conversation if absent (owned by `user.user_id`); returns `403` if owned by another user. Writes to MinIO, inserts PG row (`uploaded`), runs inline parse (`<= 5s` budget; timeout returns `201` with `status: "uploaded"` and finishes async; inline parse failure persists `status: "failed"` + `error_code` and returns `422`). |
| `GET` | `/v1/conversations/{conversation_id}/attachments/{attachment_id}` | Metadata & parse status polling (`uploaded \| ready \| failed`, lazy `expired` flag). |
| `GET` | `/v1/conversations/{conversation_id}/attachments/{attachment_id}/preview` | Re-validates `get_current_user` + ACL and streams object bytes with safe `Content-Disposition: ...; filename*=UTF-8''...`. |
| `DELETE` | `/v1/conversations/{conversation_id}/attachments/{attachment_id}` | Deletes MinIO object and DB row. |
| `POST` | `/chat/stream` | `QueryRequest` extended with `attachment_ids: list[str] = []`. |

Upload `201` response DTO (`unit_count` = page count for PDF/PPTX, sheet count for XLSX, top-level section/heading count for DOCX, line-chunk count for text/code/log, `1` for images):
```json
{
  "attachment_id": "att_...",
  "status": "uploaded | ready | failed",
  "filename": "report.pdf",
  "mime_type": "application/pdf",
  "size_bytes": 102400,
  "page_count": 12,
  "unit_count": 12,
  "error_code": null,
  "expires_at": "2027-01-31T14:00:00Z"
}
```

Unified error envelope (with optional `attachment_id` and `status` on `422` parse failures):
```json
{
  "error_message": "Attachment is still being processed.",
  "error_code": "ATTACHMENT_NOT_READY"
}
```

Error code → HTTP status contract:

| `error_code` | HTTP Status | Trigger |
| --- | --- | --- |
| `ATTACHMENT_TOO_LARGE` | `413` | File exceeds per-category or combined per-message size cap, or image exceeds `25 MP` decoded pixels |
| `ATTACHMENT_UNSUPPORTED_TYPE` | `415` | Extension or magic-number header not in allowlist |
| `ATTACHMENT_NOT_READY` | `409` | `/chat/stream` references an attachment whose `status` is `uploaded` (still parsing) |
| `ATTACHMENT_EXPIRED` | `410` | Attachment `expires_at <= now()` |
| `ATTACHMENT_FORBIDDEN` | `403` | Ownership / ACL check failed (`user_id`, `conversation_id`, or non-null `tenant_id`) |
| `ATTACHMENT_QUOTA_EXCEEDED` | `429` | Redis rate limit or per-user/per-session quota exceeded |
| `PARSE_CORRUPT` | `422` | Inline parse failed on malformed file (DB row persisted with `status: "failed"`) |
| `PARSE_ENCRYPTED` | `422` | Password-protected PDF detected (DB row persisted with `status: "failed"`) |
| `PARSE_TIMEOUT` | `201` (async) | Inline parse exceeded `5s` budget; row stays `status: "uploaded"` and completes in background |

Accepted-format allowlist:
- **Images**: `png`, `jpeg`, `webp` (validated via magic bytes).
- **Text / log / code**: `.txt`, `.md`, `.log`, `.json`, `.yaml`, `.yml`, `.xml`, `.csv`, `.py`, `.java`, `.js`, `.ts`, `.sql` (UTF-8 decodable, no NUL bytes).
- **Multimodal docs**: `.pdf` (`%PDF-` header), `.docx` (`PK\x03\x04` + `word/document.xml`), `.pptx` (`PK\x03\x04` + `ppt/presentation.xml`), `.xlsx` (`PK\x03\x04` + `xl/workbook.xml`).

### 3.2 `session_attachments` Schema

Columns: `attachment_id`, `tenant_id` (nullable), `user_id`, `conversation_id`, `storage_key`, `filename`, `mime_type`, `size_bytes`, `sha256`, `page_count` (nullable), `unit_count`, `has_images`, `extracted_text` (nullable), `status` (`uploaded | ready | failed`), `error_code` (nullable), `parse_ms` (nullable), `expires_at`, `created_at`.

- Unique/idempotent lookup on `(conversation_id, sha256)` — strictly **no cross-user deduplication**.
- `expired` is **not** stored in `status`; it is derived lazily from `expires_at <= now()`. On expiry, `extracted_text` is purged.
- Message replay stores `messages.metadata.attachments = [{id, filename, mime_type, page_count}]`. LLM history receives only a short placeholder (e.g. `[attached: q3_report.pdf, 12 pages]`).

### 3.3 `AttachmentReaderTool` Argument Contract

```text
attachment_id : str | None                      # optional; defaults to latest matching active attachment
mode          : "text" | "vision"
pages         : "1-3" | "3"                     # pdf, pptx only
section       : "heading" | "para_range:0-40"   # docx only
sheet         : "Sheet1"                        # xlsx only
rows          : "2-200"                         # xlsx, csv only
query         : "keyword"                       # any format; returns matching unit + ID
```

- Calling with only `attachment_id` returns a Table of Contents (TOC): page count, heading paths, sheet names, `has_images`.
- When `attachment_id` is omitted, the tool selects the latest active attachment (`status == 'ready' AND expires_at > now()`, ordered by `created_at DESC, attachment_id DESC`).
- Identity (`user_id`, `tenant_id`, `conversation_id`) is injected solely from server `user_context` and MUST NOT appear in the tool schema exposed to the LLM.
- Budgets: `text` `<= 6k tokens` per call; `vision` `<= 4` pages/images per turn (`tools.attachment_reader.max_vision_images_per_turn: 4`).
- `turn_metadata.trace_summary` enrichment fields: `attachment_count`, `attachment_types`, `pages_read`.

## 4. External Services & 3rd-Party API Integration

- **MinIO (S3-compatible via pinned `boto3`)**:
  - Dedicated service in `docker-compose.yml` (ports isolated from `minio-langfuse`).
  - Singleton S3 client reused across requests (never recreated per request).
  - Bucket Lifecycle rule: expire objects after `ATTACHMENTS_RETENTION_DAYS` (default `30`) and abort incomplete multipart uploads; Versioning disabled.
  - Env vars in `.env.example`: `S3_INTERNAL_ENDPOINT`, `S3_PUBLIC_ENDPOINT` (optional), `S3_BUCKET`, `S3_ACCESS_KEY`, `S3_SECRET_KEY`.
- **Vision Model Endpoint (`ChatQwenCompatible`)**:
  - Optional `llm.vision_model` in `config/app.yaml`; falls back to default model (`qwen3.8-flash`).
  - Startup capability probe executes **only** when `features.attachments_enabled=true`: sends 32x32 PNG + text via `ChatQwenCompatible`. On failure, disables attachments automatically, logs ERROR, and reports degraded status on `/health` without crashing the process.

## 5. UI/UX Design Reference (Companion `rag-chatbot-ui` Scope)

Implementation of UI components lives in the sibling `rag-chatbot-ui` repo (out of scope for this backend PR). Required UX states aligned with the API contract:
- Client `onPaste` splits `image/*` vs `text/plain`; pasted text `>= 4 KB` folds into a `pasted-snippet.txt` chip.
- Client compresses images (`<= 1600px`, screenshots `<= 2048px`) and strips EXIF before upload.
- Upload chips display `uploading / parsing` spinner (Send disabled until `ready`), `ready` thumbnail/metadata, `failed` error banner with retry, and `ATTACHMENT_EXPIRED` greyed-out chip during history replay.
- `Show Reasoning` displays `Reading attachment...` via `status_for_trace_frame` for `attachment_reader`.

## 6. Security Architecture & Operational NFRs

### 6.1 Security & Threat Mitigation
- **Hard ACL**: `attachment.user_id == user.user_id AND attachment.conversation_id == conversation.id AND conversation.user_id == user.user_id`; append `tenant_id` check only when non-null.
- **Image sanitization**: `Pillow` strictly inside `AttachmentStorage` ingest path — `Image.MAX_IMAGE_PIXELS <= 25 MP`, strip EXIF, re-encode oversized images to a deterministic server-side long-edge cap of `2048px` (clients may optionally pre-compress photos to `1600px`).
- **Magic-number validation**: ~40-line allowlist header check (see §3.1); disable JS in `pymupdf`; detect encrypted PDFs (`PARSE_ENCRYPTED`).
- **Filename sanitization**: Strip control chars and `../`; use RFC 5987 `filename*=UTF-8''...` in `Content-Disposition`.
- **Prompt Injection Defense**: Escape `</attached_file>` inside all extracted text, OCR text, and tool output; wrap inside `<attached_file name="...">...</attached_file>` with data-only instruction.
- **No Base64 Leakage**: White-listed `_trace_summary()` (`attachment_id`, `filename`, `mime_type`, `mode`, `pages`, `chars_returned`, `image_count`, `parse_ms`). Unit test asserts zero occurrences of `data:image` or `base64,` in emitted trace/span frames.
- **Rate Limiting & Quotas (all configurable)**: Redis upload rate limit `20` uploads/min/user; per-user daily caps `100` uploads/day and `200 MB`/day; per-session cap `20` active attachments/conversation. Exceeding any cap returns HTTP `429` (`ATTACHMENT_QUOTA_EXCEEDED`).

### 6.2 Performance Budgets & Retention
- **Upload limits**: Images `<= 10 MB` (max 4), text/code/log `<= 256 KB` (`<= 24k tokens` direct inject), PDF/DOCX/PPTX/XLSX `<= 20 MB` (soft 50 pages / hard 200 pages); combined max `<= 4` images AND `<= 5` docs, `<= 25 MB` total per message.
- **Latency NFRs (PO-accepted manual benchmark targets)**: 10 MB upload p95 `<= 1s`; 50-page PDF parse p95 `<= 5s`; router gate overhead `<= 50ms`; vision turn target `<= 1.5x` text-only turn.
- **Retention Reaper (`APScheduler`, daily, batched, `dry_run` flag)**:
  1. Orphaned empty sessions (`message_count = 0`, `updated_at < now() - 24h`) -> delete session + attachments + MinIO objects.
  2. Soft-deleted sessions (`status = 'deleted'`, `deleted_at < now() - conversations.purge_grace_days` [default `7`]) -> hard delete session, messages, attachment rows, MinIO objects.
  3. Inactive sessions (`conversations.inactive_retention_days` [default `30`; `0` disables]) -> same cascading cleanup.
  4. Expired attachments in still-active sessions (`expires_at <= now()` with `extracted_text IS NOT NULL` or MinIO object remaining) -> set `extracted_text = NULL` and delete MinIO object (MinIO Bucket Lifecycle serves as an independent 30-day safety backstop).
- **Metrics**: `attachment_upload_rejected_total{reason}`, `attachment_parse_duration_ms`, `attachment_vision_pages_per_turn`, `attachment_expired_hits_total`.

## 7. Key Decisions & Alternatives

- **MinIO vs. inline Base64 / local disk**: MinIO provides S3-compatible prod readiness, lifecycle expiration, and prevents Base64 leakage into logs/Langfuse.
- **Built-in `AttachmentReaderTool` vs. Skill / `pgvector`**: Tool keeps session attachments isolated from KB/Qdrant and enables deterministic server-side ACL and TOC-first budgeting.
- **Embedded image extraction vs. LibreOffice**: Avoids heavy container footprint and latency for `.docx`/`.pptx` while `pymupdf` handles PDF rendering natively.
- **30-day aligned retention**: Keeps conversation history and attachments aligned (`30` days default, configurable) to minimize broken-reference UX.

## 8. Migration, Rollout & Rollback

1. Add pinned dependencies (`boto3`, `Pillow`, `python-docx`, `python-pptx`, `openpyxl`) and `.env.example` vars.
2. Add standalone `minio` service to `docker-compose.yml` with lifecycle rule initialization.
3. Call `ensure_v2_schema` to create `session_attachments` table (additive, zero downtime).
4. Enable `features.attachments_enabled: true` after startup probe passes.
5. **Rollback**: Set `features.attachments_enabled: false` (or `FEATURES_ATTACHMENTS_ENABLED=false`) to immediately revert to pure-text legacy routing.

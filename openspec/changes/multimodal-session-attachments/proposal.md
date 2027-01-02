# Proposal: multimodal-session-attachments

## Why

Users cannot currently paste screenshots or attach files (logs, code, PDF, DOCX, PPTX, XLSX) inside the chatbot to ask questions about them. Existing `ChatQwenCompatible._build_payload` (`utils/qwen_chat.py:69`) calls `extract_text_content(msg)`, which silently drops `image_url` content blocks, and the adaptive/Laya router cannot distinguish multimodal attachment turns from standard KB queries.

We need a production-ready, pure **chatbot session attachment** capability (aligned with ChatGPT/Claude/Cursor UX) that avoids over-engineering into KB ingestion or a second vector store, while meeting enterprise security, retention, observability, and zero-regression standards.

## What Changes

1. **Multimodal LLM Adapter (`ChatQwenCompatible`)**:
   - Preserve OpenAI-compatible `image_url` content parts in `utils/qwen_chat.py` while keeping plain-text payloads byte-for-byte identical.
   - Add optional `llm.vision_model` config (fallback to `qwen3.8-flash`) and a startup 32x32 PNG probe (only when `features.attachments_enabled=true`) that gracefully disables attachments and exposes degraded status on `/health` if unsupported.
2. **Temporary Object Storage (MinIO) & Metadata (`session_attachments`)**:
   - Add standalone `minio` service to `docker-compose.yml` (isolated from `minio-langfuse`) with 30-day Bucket Lifecycle backstop and Versioning disabled.
   - Add `AttachmentStorage` (`boto3` + `Pillow` EXIF stripping / 25 MP decompression-bomb cap + ~40-line magic-number validator).
   - Add PostgreSQL `session_attachments` table via existing `ensure_v2_schema` / `metadata.create_all` pattern with conversation-scoped `(conversation_id, sha256)` idempotent deduplication and lazy expiry from `expires_at`.
   - Enforce single transport path (`Upload -> MinIO -> AttachmentReaderTool -> VLM`); prohibit inline Base64 in `/chat/stream`.
3. **Authenticated Attachment API (`/v1/conversations/{conversation_id}/attachments`)**:
   - Add `POST` (multipart upload + `<= 5s` inline parse budget, async fallback), `GET` (metadata/status polling), `GET /preview` (authenticated backend streaming proxy), and `DELETE`.
   - Extend `QueryRequest` on `POST /chat/stream` with `attachment_ids: list[str] = []`.
   - Return structured `{ "error_message": "...", "error_code": "..." }` errors with explicit HTTP statuses (`409 ATTACHMENT_NOT_READY`, `403 ATTACHMENT_FORBIDDEN`, `429 ATTACHMENT_QUOTA_EXCEEDED`, etc.).
4. **Built-in `AttachmentReaderTool` & Attachment-Aware Router**:
   - Add `AttachmentReaderTool` in `handler/tools/` with `BaseTool.is_enabled()`, explicit args (`attachment_id`, `mode`, `pages`, `section`, `sheet`, `rows`, `query`), TOC-first output, `pymupdf` PDF page rendering, embedded-image extraction for `.docx`/`.pptx` (no LibreOffice), server-context-only identity injection, `</attached_file>` prompt-injection escaping, and allowlisted `_trace_summary()`.
   - Gate router using `resolved_ids = request.attachment_ids ∪ active session attachments`: empty -> 100% legacy router; non-empty default -> direct multimodal chat; non-empty + KB/SOP intent -> hybrid existing `document_retriever` with question + TOC/summary.
5. **Observability, Security & Retention Cleanup**:
   - Add `attachment_reader` mapping in `status_for_trace_frame` before the `"retriever"` check; enrich `turn_metadata.trace_summary`.
   - Add daily `APScheduler` reaper job (with `dry_run` flag) cleaning orphaned empty sessions (>24h), soft-deleted sessions (>7d grace), and inactive sessions (>30d, configurable; `0` disables).
   - Add Redis upload rate limiting, per-user/per-session quotas, and Prometheus metrics.

## Capabilities

- `multimodal-session-attachments`: Pure chatbot session attachment upload, validation, MinIO storage, preview proxy, `session_attachments` persistence, `AttachmentReaderTool`, `ChatQwenCompatible` multimodal payloads, Attachment-Aware Router, trace/Langfuse safety invariants, and 30-day retention cleanup.

## Impact

```yaml
paths:
  - utils/qwen_chat.py
  - utils/llm_content.py
  - api/chat_routes.py
  - api/conversations_v1_routes.py
  - api/attachment_routes.py
  - conversation/v2_models.py
  - services/attachment_storage.py
  - services/attachment_parser.py
  - services/retention_cleanup.py
  - handler/tools/attachment_reader_tool.py
  - handler/agent/adaptive_router.py
  - handler/agent/langgraph_rag.py
  - handler/trace.py
  - config/app.yaml
  - docker-compose.yml
  - requirements.txt
  - .env.example
  - app.py
  - tests/unit/**
  - tests/handler/**
  - tests/api/**
```

- **Database**: Adds `session_attachments` table (non-breaking; no changes to existing columns except storing `metadata.attachments` JSON on messages).
- **Infrastructure**: Adds standalone `minio` service to `docker-compose.yml` (must not collide with `minio-langfuse` ports).
- **Dependencies**: Adds pinned `boto3`, `Pillow`, `python-docx`, `python-pptx`, `openpyxl`.
- **Security**: Adds authenticated upload/preview/delete endpoints, EXIF stripping, magic-number validation, server-side identity injection, and `<attached_file>` prompt-injection boundary.
- **Rollback**: Setting `features.attachments_enabled: false` immediately restores legacy text-only behavior.

## Out of Scope

- Knowledge Base (KB) ingestion, Qdrant writes, or any second vector store (`pgvector` chunk indexing).
- Full-page rendering of `.docx` / `.pptx` via LibreOffice.
- ClamAV virus scanning (tracked as a follow-up security enhancement).
- Investigating the separate `document_retriever` 31s latency issue observed during prior testing.
- Frontend UI implementation in the sibling `rag-chatbot-ui` repository (tracked separately after backend API contract stabilizes; design documented in `design.md`).
- Exposing MinIO directly to browsers via presigned URLs in v1.

## Dependencies & Assumptions

- Existing `pymupdf` (`fitz`) is available for PDF text extraction and page rendering (`page.get_pixmap()`).
- Existing `APScheduler` and Redis client are reused for retention cleanup and upload rate limiting.
- `AuthUser.tenant_id` may be `None` in default/demo Keycloak mode; hard ACL checks `user_id` and `conversation_id`, adding `tenant_id` only when non-null.
- `debug/trace` SSE frames remain gated by `user.role == "admin"` on the backend (`api/chat_routes.py:148`).
- Alembic is not currently installed in the repo; `ensure_v2_schema` / `metadata.create_all` pattern is followed.

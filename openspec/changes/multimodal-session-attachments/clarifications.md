# Clarifications: multimodal-session-attachments

> Requirement: "Chatbot multimodal session attachments (image paste and file upload) with MinIO storage, AttachmentReaderTool, ChatQwenCompatible multimodal support, Attachment-Aware Router, and 30-day retention cleanup"
> Mode: no-grill (self-settled from approved intake design doc)

## Intake Sources (`intake/index.yaml`)

- File: `intake/files/01-multimodal_attachment_e2e_design.md` — Chatbot 图片粘贴与文件附件 E2E 方案（Review 修订版 · Track A 设计输入） (sha256: `ad8696edabe7`)

## Requirement
Enable pure chatbot session multimodal attachments (image paste and document upload) with MinIO S3-compatible temporary storage, PostgreSQL `session_attachments` metadata, built-in `AttachmentReaderTool`, `ChatQwenCompatible` multimodal content-part preservation, Attachment-Aware Router gating, and 30-day configurable retention & dead-session cleanup.

## Settled decisions

1. **Scope boundary (pure chatbot session attachments)**: Attachments are strictly scoped to the chatbot conversation session (ChatGPT/Claude/Cursor style). No KB ingestion, no Qdrant writes, and no second vector store (`pgvector` chunk table is explicitly out of scope).
2. **Object storage & single transport path**: Use standalone **MinIO** (S3-compatible via `boto3`, separate from `minio-langfuse`). All images and files follow the single path `Upload -> MinIO -> AttachmentReaderTool -> VLM`. Inline Base64 inside `/chat/stream` requests is prohibited. MinIO is not exposed directly to browsers; previews are proxied via an authenticated backend endpoint (`GET /v1/conversations/{conversation_id}/attachments/{attachment_id}/preview`).
3. **Retention & dead-session cleanup (PO confirmed)**:
   - `attachments.retention_days` defaults to `30` (configurable, e.g. `1` or `7`).
   - `conversations.inactive_retention_days` defaults to `30` (aligned with attachments; `0` disables).
   - `conversations.purge_grace_days` defaults to `7` for soft-deleted conversations.
   - Orphaned empty conversations (`message_count = 0` and `updated_at < now() - 24h`) are reaped daily via `APScheduler` (with a `dry_run` flag and batched deletes).
   - MinIO Bucket Lifecycle rule acts as a 30-day backstop (plus abort incomplete multipart uploads), with Versioning disabled.
   - Stored `status` enum is `uploaded | ready | failed` only; `expired` is derived lazily from `expires_at`, and `extracted_text` is purged on expiry.
4. **Database schema & idempotency**: Single PostgreSQL table `session_attachments` initialized via existing `ensure_v2_schema` / `metadata.create_all` pattern (Alembic absence is documented as existing tech debt). Deduplication is scoped strictly to `(conversation_id, sha256)` — never cross-user. Replay metadata is saved on `messages.metadata.attachments` with short placeholders in LLM history rather than full text.
5. **Tool vs. Skill**: Implement a built-in `AttachmentReaderTool` under `handler/tools/` (not a Skill), gated by `BaseTool.is_enabled()` (`tools.attachment_reader.enabled`). Identity (`user_id`, `tenant_id`, `conversation_id`) comes strictly from server `user_context`, never from LLM arguments.
6. **Format-specific vision handling**:
   - PDF uses `pymupdf` (`page.get_pixmap()`) for on-demand page rendering (<= 1600px, or 2048px for screenshots).
   - `.docx` and `.pptx` extract embedded images via `python-docx` / `python-pptx`; LibreOffice full-page rendering is excluded.
   - Initial call with only `attachment_id` returns a Table of Contents (TOC).
   - Single `text` call cap: `<= 6k tokens`; single turn `vision` cap: `3-4` pages/images.
7. **Image validation & dependencies**: Pin `boto3`, `Pillow`, `python-docx`, `python-pptx`, and `openpyxl`. `Pillow` is restricted strictly to the `AttachmentStorage` ingest path to enforce `Image.MAX_IMAGE_PIXELS <= 25 MP`, strip EXIF, and re-encode oversized edges. Magic-number validation uses a ~40-line allowlist table.
8. **Upload limits**:
   - Pasted text: `< 4 KB` inline; `>= 4 KB` folded into a pasted-text chip (`pasted-snippet.txt`).
   - Images (`png`, `jpeg`, `webp`): `<= 10 MB` raw.
   - Text/log/code: `<= 256 KB` (`<= 24k tokens` direct inject cap).
   - Multimodal docs (`.pdf`, `.docx`, `.pptx`, `.xlsx`): `<= 20 MB` (soft 50 pages / hard 200 pages).
   - Combined per message: `<= 4` images AND `<= 5` documents, `<= 25 MB` total.
9. **Vision model & startup probe**: `config/app.yaml` adds optional `llm.vision_model` (fallback to default model `qwen3.8-flash`). Startup probe runs only when `features.attachments_enabled=true`, sending a 32x32 PNG + text via `ChatQwenCompatible`. On failure, attachments are automatically disabled with an ERROR log and `/health` degraded status without crashing the process.
10. **Attachment-Aware Router**: `resolved_ids = request.attachment_ids ∪ active session attachments`. Empty set uses 100% legacy router. Non-empty defaults to direct multimodal chat (skipping KB retrieval). Non-empty with KB/SOP intent (reusing `LayaSystem1Router` label or `adaptive_router.py` regex) runs hybrid retrieval passing user question + attachment TOC/summary to existing `document_retriever` (no extra keyword-extraction LLM call).
11. **Auth, ACL & Observability**: Hard ACL checks `user_id` and `conversation_id` (and `tenant_id` only when non-null). Prompt-injection defense escapes `</attached_file>` and wraps attachment/OCR/tool content in `<attached_file>`. `status_for_trace_frame` maps `attachment_reader` before the `"retriever"` check. `_trace_summary()` uses an explicit allowlist; unit tests assert no `data:image` or `base64,` appears in emitted trace/span frames. `features.attachments_enabled` acts as the instant rollback kill-switch.
12. **API path convention**: Follow existing `api/conversations_v1_routes.py` (`prefix="/v1"` with `/conversations/{conversation_id}/attachments`).
13. **Phase 0 already complete**: Frontend `ExecutionTracePanel.jsx` visible step count fix (`9 steps` -> `5 steps`) is already implemented and tested.

## Open questions
<!-- (none) -->

## Review round 1 clarifications (PR #41)
- HTTP status mapping explicitly pinned in `design.md §3.1` (`413`, `415`, `409`, `410`, `403`, `429`, `422` for inline parse failure with stored `status: "failed"`, `201` async on `>5s` timeout).
- `POST` auto-creates a missing `conversation_id` owned by `user.user_id` (`403` if owned by another user).
- Quota defaults pinned (configurable): `20` uploads/min/user (Redis), `100` uploads/day and `200 MB`/day per user, `20` active attachments/conversation.
- Vision budget pinned to `<= 4` pages/images per turn; deterministic server-side long-edge cap pinned to `2048px`.
- Hybrid KB/SOP intent trigger pinned to `adaptive_router.py` regex (`SOP|规范|流程|制度|policy|knowledge base|内部文档`, case-insensitive).
- Daily `APScheduler` reaper includes Rule 4 for expired attachments in still-active sessions (`extracted_text = NULL` + MinIO object delete; Bucket Lifecycle as independent backstop).

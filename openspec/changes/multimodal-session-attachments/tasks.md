# Tasks: multimodal-session-attachments

## 1. ChatQwenCompatible Multimodal & Startup Probe
- [x] 1.1 [TEST] Add failing unit tests for `ChatQwenCompatible._build_payload` multimodal `image_url` preservation and plain-text parity (`tests/unit/test_qwen_chat_multimodal.py`)
  - verify: `pytest tests/unit/test_qwen_chat_multimodal.py -q` -> PASS (3 passed)
- [x] 1.2 [IMPL] Update `utils/qwen_chat.py` to preserve `image_url` content parts while keeping plain-text payloads byte-for-byte identical
  - evidence: `pytest tests/unit/test_qwen_chat_multimodal.py -q` -> PASS
- [x] 1.3 [TEST] Add failing unit tests for startup vision probe soft-disable and skip-when-disabled (`tests/unit/test_vision_probe.py`)
  - verify: RED confirmed (`ModuleNotFoundError: services.vision_probe`), then PASS (3 passed)
- [x] 1.4 [IMPL] Implement `services/vision_probe.py` and wire optional `llm.vision_model` & `features.attachments_enabled` into `config/app.yaml`, `.env.example`, and `app.py` `/health`
  - evidence: `pytest tests/unit/test_vision_probe.py -q` -> PASS (3 passed)

## 2. Storage, Validation & Database Schema
- [x] 2.1 [TEST] Add failing unit tests for magic-number allowlist, extension validation, oversized/combined caps (`tests/unit/test_attachment_validation.py`)
  - verify: RED confirmed (`ModuleNotFoundError: services.attachment_validation`), then PASS
- [x] 2.2 [IMPL] Implement `services/attachment_validation.py` (~40-line allowlist header check, UTF-8/NUL check, OOXML part check, filename sanitizer)
  - evidence: `pytest tests/unit/test_attachment_validation.py -q` -> PASS
- [x] 2.3 [TEST] Add failing unit tests for `Pillow` EXIF stripping, 25 MP limit, 2048px edge cap, and MinIO S3 client (`tests/unit/test_attachment_storage.py`)
  - verify: RED confirmed (`ModuleNotFoundError: services.attachment_storage`), then PASS
- [x] 2.4 [IMPL] Implement `services/attachment_storage.py`, `services/attachment_parser.py`, `SessionAttachment` model in `conversation/v2_models.py`, standalone `minio` in `docker-compose.yml`, and pinned deps in `requirements.txt`
  - evidence: `pytest tests/unit/test_attachment_storage.py tests/unit/test_attachment_validation.py -q` -> PASS

## 3. Authenticated Attachment API & ACL
- [x] 3.1 [TEST] Add failing unit tests for ACL enforcement (cross-user denial, NULL `tenant_id` owner access) (`tests/unit/test_attachment_acl.py`)
  - verify: RED confirmed (`ModuleNotFoundError: services.attachment_acl`), then PASS
- [x] 3.2 [TEST] Add failing API tests for `POST`, `GET`, `GET /preview`, `DELETE`, auto-create conversation, `sha256` idempotency, `422` parse failure, `410` expired, and `429` quota (`tests/api/test_attachment_routes.py`)
  - verify: RED confirmed (`ModuleNotFoundError: api.attachment_routes`), then PASS (5 passed in 0.72s)
- [x] 3.3 [IMPL] Implement `api/attachment_routes.py`, register router in `app.py`, and add `attachment_ids: list[str] = []` to `api/chat_routes.py`
  - evidence: `pytest tests/api/test_attachment_routes.py tests/unit/test_attachment_acl.py -q` -> PASS

## 4. AttachmentReaderTool, Router Gate & Trace Mapping
- [x] 4.1 [TEST] Add failing unit tests for server-context-only identity, `</attached_file>` escaping, allowlisted `_trace_summary()` (zero `data:image`/`base64,`), TOC-first, PDF `pymupdf` render vs DOCX/PPTX embedded images (`tests/unit/test_attachment_reader_tool.py`)
  - verify: RED confirmed (`ModuleNotFoundError: handler.tools.attachment_reader_tool`), then PASS
- [x] 4.2 [IMPL] Implement `handler/tools/attachment_reader_tool.py`
  - evidence: `pytest tests/unit/test_attachment_reader_tool.py -q` -> PASS
- [x] 4.3 [TEST] Add failing unit tests for empty/default/hybrid router branches, follow-up active-set resolution (`tests/handler/test_attachment_router.py`), and `status_for_trace_frame` ordering (`tests/handler/test_live_trace_streaming.py`)
  - verify: RED confirmed (`ImportError: resolve_attachment_route`), then PASS
- [x] 4.4 [IMPL] Implement attachment-aware routing helper in `handler/agent/adaptive_router.py` and `attachment_reader` status mapping in `handler/generic_query_handler.py`
  - evidence: `pytest tests/handler/test_attachment_router.py tests/handler/test_live_trace_streaming.py -q` -> PASS

## 5. Retention Cleanup & Verification
- [x] 5.1 [TEST] Add failing unit tests for lazy expiry, `extracted_text` purge, and 4-rule daily reaper incl. `dry_run` and `0` disables (`tests/unit/test_retention_cleanup.py`)
  - verify: RED confirmed (`ImportError: SessionAttachment`), then PASS
- [x] 5.2 [IMPL] Implement `services/retention_cleanup.py`
  - evidence: `pytest tests/unit/test_retention_cleanup.py -q` -> PASS
- [x] 5.3 [VERIFY] Run full unit/API/regression test suite and `asdlc verify multimodal-session-attachments`
  - evidence: `pytest` across all 11 test files -> 46 passed (41 + 5 after fixture fix)

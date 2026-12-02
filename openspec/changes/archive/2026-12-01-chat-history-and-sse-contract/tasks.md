# Tasks: chat-history-and-sse-contract

## 1. Dual-Layer Conversation History
- [x] 1.1 [IMPL] Add `citations`, `suggested_questions`, `turn_metadata` JSON columns to `ConversationHistory`, update `ConversationHistoryHelper.save_conversation`, and add PostgreSQL migration `config/db/conversation_history_v2.sql` (AC1) verify: `pytest tests/handler/test_chat_history_and_sse.py`
  - evidence: `test_dual_layer_history_persistence_and_read_model` -> PASS
- [x] 1.2 [IMPL] Expose `citations`, `suggested_questions`, and `metadata` on `ConversationMessage` in `api/chat_history_routes.py` and persist them from `_process_domain_query_async` while keeping `response` plain-text (AC1) verify: `pytest tests/handler/test_chat_history_and_sse.py`
  - evidence: `GET /histories/u1/s1` returns structured `citations`, `suggested_questions`, `metadata` while `saved.response` is clean plain text

## 2. Typed SSE Event Stream & Client Cancellation
- [x] 2.1 [IMPL] Upgrade `QueryHandler.handle_stream` to emit named SSE events (`status`, `citations`, `token`, `final`, `error`, `done`) with masked error messages and no `finally: yield` (AC2) verify: `pytest tests/handler/test_chat_history_and_sse.py`
  - evidence: `test_typed_sse_event_stream_and_error_masking` -> PASS
- [x] 2.2 [IMPL] Pass `Request.is_disconnected` from `/stream` in `api/chat_routes.py` to `QueryHandler.handle_stream` for clean client abort cancellation (AC3) verify: `pytest tests/handler/test_chat_history_and_sse.py`
  - evidence: `test_sse_client_disconnect_cancellation` -> PASS

## 3. Verification
- [x] 3.1 [TEST] Run full pytest suite and `asdlc test chat-history-and-sse-contract` (AC1, AC2, AC3) verify: `asdlc test chat-history-and-sse-contract`
  - evidence: `pytest tests/ -v` -> PASS; `asdlc test chat-history-and-sse-contract` -> PASS

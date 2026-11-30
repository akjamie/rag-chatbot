# Proposal: Dual-Layer Chat History & Typed SSE Streaming Contract

## Why
Currently, `ConversationHistory` stores only a flat `(user_input, response)` pair. Storing plain text loses `citations` and `suggested_questions` on UI session reload, while storing raw JSON pollutes LLM prompt history. Meanwhile, `/stream` emits untyped chunks without lifecycle events (`status`, `citations`, `final`) or client disconnect cancellation. Both contracts are foundational P0 dependencies for LangGraph streaming, Eval trace-to-dataset, and the clean UI Evidence Drawer.

## What Changes
- **Dual-Layer Chat History**: Extend `ConversationHistory` with `citations`, `suggested_questions`, and `turn_metadata` (`JSON`) columns; persist clean plain-text `answer` in `response` and structured artifacts in the JSON columns; expose them on `ConversationMessage` in `api/chat_history_routes.py`.
- **Typed SSE Event Stream**: Upgrade `QueryHandler.handle_stream` and `/stream` in `api/chat_routes.py` to emit named SSE `event:` frames (`status`, `citations`, `token`, `final`, `error`, `done`) and honor `request.is_disconnected()` for client cancellation.
- **SQL Migration**: Provide idempotent `ALTER TABLE` SQL for PostgreSQL `conversation_history` alongside SQLAlchemy model defaults.

## Capabilities
- **Dual-Layer Chat History Read-Model**: Separate clean LLM memory text from rich UI/audit JSON artifacts.
- **Typed SSE Event Protocol & Cancellation**: Real-time lifecycle events (`status`, `citations`, `token`, `final`, `error`, `done`) with clean client abort handling.

## Impact
- `conversation/__init__.py`, `conversation/conversation_history_helper.py`, `api/chat_history_routes.py`, `handler/generic_query_handler.py`, `api/chat_routes.py`, `config/db/conversation_history_v2.sql`, `tests/`.

## Out of Scope
- Replacing `ReActAgent` with LangGraph `StateGraph` (scheduled in Phase 2 `migrate-langgraph-hybrid-rag`).
- Frontend `rag-chatbot-ui` `fetch` SSE client (paired UI change).

## Dependencies & Assumptions
- Depends on `restore-runtime-baseline` (merged & archived on `main`).
- Assumes SQLAlchemy `JSON` type works across PostgreSQL (prod/Docker) and SQLite (unit tests).

## Test Strategy
- `pytest tests/conversation/test_conversation_history_helper.py tests/handler/test_chat_history_and_sse.py`

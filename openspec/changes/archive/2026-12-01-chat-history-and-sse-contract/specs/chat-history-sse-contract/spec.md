# Capability: Dual-Layer Chat History & Typed SSE Contract

## Purpose
Separate clean LLM conversation memory from structured UI/audit read-model artifacts (`citations`, `suggested_questions`, `turn_metadata`), and standardize `/stream` on typed SSE lifecycle events with client disconnect cancellation.

## ADDED Requirements

### Requirement: Dual-Layer Conversation History Persistence and Read-Model
`ConversationHistory` SHALL persist the plain-text assistant answer in `response` while storing `citations`, `suggested_questions`, and `turn_metadata` in dedicated JSON columns, and `GET /histories/{user_id}/{session_id}` SHALL return these structured fields on `ConversationMessage`.

#### Scenario: Persist and reload a domain turn with citations without polluting LLM text
- **GIVEN** a completed domain query producing an answer, citations, suggested questions, and metadata
- **WHEN** `ConversationHistoryHelper.save_conversation` persists the turn and `GET /histories/{user_id}/{session_id}` is called
- **THEN** `ConversationHistory.response` contains only the clean plain-text answer, while `ConversationMessage` returns `citations`, `suggested_questions`, and `metadata` intact.

**Acceptance criteria**
- [ ] AC1: `ConversationHistory` and `ConversationMessage` store and expose `citations`, `suggested_questions`, and `metadata` separately from plain-text `response` (test: tests/handler/test_chat_history_and_sse.py)

### Requirement: Typed SSE Event Stream Protocol
`QueryHandler.handle_stream` and `/stream` SHALL emit named SSE `event:` frames (`status`, `citations`, `token`, `final`, `error`, `done`) and terminate with `event: done` and `data: [DONE]` without yielding inside a `finally` block.

#### Scenario: Stream typed lifecycle events for a query
- **GIVEN** a streaming query request to `POST /stream`
- **WHEN** `QueryHandler.handle_stream` executes
- **THEN** it emits `event: status`, `event: citations` (when present), `event: token` with `delta`, `event: final`, and `event: done` with `data: [DONE]`.

**Acceptance criteria**
- [ ] AC2: `QueryHandler.handle_stream` and `/stream` emit typed SSE events (`status`, `citations`, `token`, `final`, `done`) and mask raw errors in `event: error` (test: tests/handler/test_chat_history_and_sse.py)

### Requirement: Client Disconnect Cancellation During Streaming
`QueryHandler.handle_stream` SHALL accept an `is_disconnected` async callback from `Request.is_disconnected` and halt stream emission cleanly when the client disconnects.

#### Scenario: Client aborts an active SSE stream
- **GIVEN** an active SSE stream where `is_disconnected()` returns `True` mid-stream
- **WHEN** `handle_stream` checks disconnect status between chunks
- **THEN** it stops emitting further `token` or `final` events cleanly without raising `RuntimeError`.

**Acceptance criteria**
- [ ] AC3: `handle_stream` stops cleanly when `is_disconnected()` returns `True` (test: tests/handler/test_chat_history_and_sse.py)

## Constraints & NFRs
- Backward compatibility: `ConversationHistoryHelper.save_conversation` callers omitting `citations`, `suggested_questions`, or `turn_metadata` MUST continue to work with empty defaults.
- Error events SHALL NOT leak internal exception strings or credentials.

## Out of Scope
- Migrating `ReActAgent` to LangGraph `StateGraph` / `PostgresSaver` (Phase 2).
- Frontend `rag-chatbot-ui` implementation (paired UI change).

## Test Strategy
Automated pytest unit and FastAPI `TestClient` tests in `tests/handler/test_chat_history_and_sse.py` and `tests/conversation/test_conversation_history_helper.py` using SQLite in-memory DB and mocked handlers.

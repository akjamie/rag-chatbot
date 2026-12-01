# Technical Design: Dual-Layer Chat History & Typed SSE Streaming Contract

## Architecture & Component Interaction
```mermaid
flowchart LR
    Client["UI / Client"] -->|POST /stream| Routes["api/chat_routes.py"]
    Routes -->|"is_disconnected"| Stream["QueryHandler.handle_stream"]
    Stream -->|"event: status / citations / token / final / done"| Client
    Stream -->|"plain answer + JSONB artifacts"| Helper["ConversationHistoryHelper"]
    Helper --> DB[("conversation_history\n(response + citations + suggested_questions + turn_metadata)")]
    Client -->|"GET /histories/{user}/{session}"| HistRoutes["api/chat_history_routes.py"]
    HistRoutes --> Helper
```

## Interface Contracts & Schemas
- **Database (`ConversationHistory`)**:
  - `response`: `Text` (clean plain-text assistant answer for LLM memory).
  - `citations`: `JSON` (list of structured citation dicts, default `list`).
  - `suggested_questions`: `JSON` (list of follow-up strings, default `list`).
  - `turn_metadata`: `JSON` (dict with `route`, `confidence`, `refusal`, `usage`, `status`, default `dict`).
- **SSE Wire Format**:
  - `event: status\ndata: {"step": "...", "label": "..."}\n\n`
  - `event: citations\ndata: {"citations": [...]}\n\n`
  - `event: token\ndata: {"delta": "..."}\n\n`
  - `event: final\ndata: {"data": {...}, "user_input": "..."}\n\n`
  - `event: error\ndata: {"error_message": "..."}\n\n`
  - `event: done\ndata: [DONE]\n\n`

## Security & Operational NFRs
- Error events mask internal exception details (`str(e)` never exposed).
- Client disconnect (`is_disconnected()`) halts SSE emission cleanly without `GeneratorExit` / `RuntimeError`.

## Out of Scope
- LangGraph `PostgresSaver` graph migration (Phase 2).
- UI `fetch` ReadableStream client (paired UI PR).

## Test Strategy
- `tests/conversation/test_conversation_history_helper.py`
- `tests/handler/test_chat_history_and_sse.py`

# Clarifications: chat-history-and-sse-contract

> Requirement: "Establish industry-standard Dual-Layer Chat History (clean LLM memory vs rich UI JSON read-model) and Typed SSE Event Streaming with client disconnect cancellation."

## Settled decisions
- **Dual-Layer History**: Keep `ConversationHistory.response` as clean plain-text `answer` for LLM working memory, and add `citations`, `suggested_questions`, and `turn_metadata` JSON columns (SQLAlchemy `JSON`, compatible with PostgreSQL and SQLite) exposed on `ConversationMessage` in `GET /histories/{user_id}/{session_id}` so UI reloads preserve citations and metadata without polluting LLM prompts.
- **Typed SSE Event Stream**: `/stream` emits named SSE events (`status`, `citations`, `token`, `final`, `error`, `done`) with `event: <name>\ndata: <json>\n\n` format, ending cleanly with `event: done\ndata: [DONE]\n\n` without yielding inside `finally`.
- **Client Disconnect / Cancellation**: `/stream` passes `request.is_disconnected` to `QueryHandler.handle_stream` so client abort stops emission immediately and persists partial/stopped state safely.
- **UI Alignment**: `rag-chatbot-ui` will consume this contract in a paired follow-up change using `fetch` + `ReadableStream` + `AbortController`.

## Risks
- Existing SQLite/PostgreSQL databases need `citations`, `suggested_questions`, and `turn_metadata` columns added via SQL migration / `ALTER TABLE` or `create_all`; default empty values ensure backward compatibility.

# Clarifications: fix-reactagent-tooldescription-args-mism

## Settled decisions
1. **Debug Trace Transport & Mode Control**: Option A — `/chat/stream` accepts an optional `debug: bool = False` flag in the request body (`ChatRequest`). The backend only emits structured `event: trace` SSE frames (containing node/step name, phase, LLM model, tool name, sanitized input/output summaries, and `duration_ms`) when `debug=True`.
2. **Debug Trace Persistence**: Option A — Live-turn / session-memory only on the client for this change; no database schema migration to `conversation_history`.
3. **Debug Trace Error & Panel Behavior**: Option A — Backend emits a terminal `trace` error node (with `node`, `error_type`, `request_id`, `duration_ms`) before the sanitized `event: error` frame when `debug=True`, enabling the UI to auto-expand the trace panel on failure while keeping `event: error` user-facing text sanitized.

## Open questions
None.

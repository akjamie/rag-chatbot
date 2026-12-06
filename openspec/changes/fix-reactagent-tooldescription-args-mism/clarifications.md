# Clarifications: fix-reactagent-tooldescription-args-mism

## Settled decisions
1. **Debug Trace Transport & Mode Control**: Option A — `QueryRequest` in `api/chat_routes.py` accepts an optional `debug: bool = False` flag. `stream_query` passes `debug=request.debug` to `QueryHandler.handle_stream(..., debug=request.debug)`. The backend only emits structured `event: trace` (`schema_version: "trace.v1"`) SSE frames when `debug=True` AND `features.debug_trace_enabled` is explicitly `True` (code-level default is `False`, fail-closed).
2. **Debug Trace Persistence**: Option A — Live-turn / session-memory only on the client for this change; no database schema migration to `conversation_history`.
3. **Debug Trace Error & Panel Behavior**: Option A — On exception when debug tracing is active, the backend emits a terminal `event: trace` frame conforming to the exact `trace.v1` schema (`node: "error"`, `phase: "error"`, `model: null`, `tool: null`, `input: {}`, `output: {"error_type": ..., "error_message": <redacted>}`, `duration_ms`, `trace_id`, `request_id`) before emitting the sanitized `event: error` frame.

## Open questions
None.

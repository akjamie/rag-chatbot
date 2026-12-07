# Clarifications: fix-mdctaskfactory-python-3-12

## Settled decisions
1. **Python 3.12 `MDCTaskFactory.create_task` signature**: Accept `context=None` and `**kwargs` in `MDCTaskFactory.create_task`, forwarding `context` to `asyncio.Task(...)` when provided.
2. **Missing `X-Request-Id` / `X-Session-Id` headers**: Resolve `request_id = x_request_id or get_id()` and `session_id = x_session_id or get_id()` in `api/chat_routes.py` (`process_query` and `stream_query`) and echo them in `X-Request-Id` / `X-Session-Id` response headers.
3. **`SuggestedQuestionsGenerator.run` enablement check**: Support `self.is_enabled` from `BaseTool` while preserving compatibility with `self.enabled` if explicitly set on instances.

## Open questions
None.

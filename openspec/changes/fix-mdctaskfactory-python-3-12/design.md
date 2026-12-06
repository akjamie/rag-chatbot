# Technical Design: fix-mdctaskfactory-python-3-12

## Architecture & Component Interaction

```mermaid
flowchart LR
    Client["Client"] -->|POST /stream or /completion| Routes["api/chat_routes.py"]
    Routes -->|"session_id = x_session_id or get_id()\nrequest_id = x_request_id or get_id()"| QH["QueryHandler"]
    QH -->|asyncio.create_task(..., context=...)| MDC["MDCTaskFactory.create_task(loop, coro, *, name=None, context=None, **kwargs)"]
    QH --> SQ["SuggestedQuestionsGenerator.run() -> is_enabled"]
```

## Interface Contracts
- `MDCTaskFactory.create_task(loop, coro, *, name=None, context=None, **kwargs) -> asyncio.Task`: forwards `context` to `asyncio.Task(...)` when provided.
- `api/chat_routes.py`: `process_query` and `stream_query` resolve `session_id = x_session_id or get_id()` and `request_id = x_request_id or get_id()` and echo both in `X-Session-Id` / `X-Request-Id` response headers.
- `SuggestedQuestionsGenerator.run`: checks `self.enabled if hasattr(self, "enabled") else self.is_enabled`.

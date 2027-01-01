# Tasks: stream-execution-trace-events-live

- [x] Add `_traced_async_tool` helper in `handler/agent/react_agent.py` preserving `contextvars.copy_context().run` across `asyncio.to_thread` and wire `coroutine=...` on `Tool(...)` (verified: `pytest tests/handler/test_live_trace_streaming.py` -> 1 passed).
- [x] [TEST] Add unit test verifying `trace` events are yielded before final `done`/`token` when `ReActAgent` runs a slow synchronous tool (verified: `tests/handler/test_live_trace_streaming.py` -> 1 passed).
- [x] Run `pytest` on handler/trace tests and verify full regression suite (verified: `pytest` -> all tests passed).

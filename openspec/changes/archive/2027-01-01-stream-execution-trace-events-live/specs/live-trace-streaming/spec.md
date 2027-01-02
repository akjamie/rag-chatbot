# Spec: Live Streaming Execution Trace

## Purpose
Stream execution trace events live during SSE chat without blocking the asyncio event loop.

## ADDED Requirements

### Requirement: Non-blocking async tool execution
`ReActAgent._init_tools` MUST attach an async `coroutine` handler to each `Tool` using `asyncio.to_thread` with `contextvars.copy_context().run` so `emit_trace` frames from `retriever` (`start`, `end`, `error`) are enqueued to `handle_stream`'s `trace_queue` without blocking the asyncio event loop.

#### Scenario: Slow synchronous retriever emits live trace events before final answer
- **GIVEN** `debug=True` and a synchronous `document_retriever` tool taking >100ms
- **WHEN** `GenericQueryHandler.handle_stream` executes the domain query
- **THEN** `event: trace` frames for `router` and `retriever` (`start`/`end`) are yielded before the first `token` and `done` events.

**Acceptance criteria**
- [ ] AC1: Synchronous tool calls inside `ReActAgent` run off the event loop via `asyncio.to_thread` while preserving `contextvars` trace context (test: tests/handler/test_live_trace_streaming.py)
- [ ] AC2: `GenericQueryHandler.handle_stream` yields `event: trace` frames before the first `token` and `done` events (test: tests/handler/test_live_trace_streaming.py)

## Test Strategy
- Unit test in `tests/handler/test_live_trace_streaming.py` mocking a slow synchronous tool inside `ReActAgent` and asserting `trace` SSE frames arrive before `token` / `done`.

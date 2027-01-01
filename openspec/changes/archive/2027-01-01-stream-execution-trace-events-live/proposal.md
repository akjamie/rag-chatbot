# Proposal: Stream Execution Trace Events Live During SSE Chat

## Problem
During SSE `/chat/stream` execution in Debug Mode, synchronous tool invocations (`document_retriever`) run directly on the asyncio event loop inside `ReActAgent`, blocking `GenericQueryHandler.handle_stream` from draining and yielding `trace` SSE frames until the entire retrieval + generation pipeline finishes.

## Solution
Wrap `ReActAgent` tool execution in an async coroutine (`Tool(..., coroutine=async_tool_func)`) that offloads synchronous `tool.run` to a worker thread via `asyncio.to_thread` while preserving the active `contextvars` trace context (`copy_context().run`). Branch also includes `config/app.yaml` (`hybrid_enabled: true`) and `AGENTS.md` from prior SDLC syncs.

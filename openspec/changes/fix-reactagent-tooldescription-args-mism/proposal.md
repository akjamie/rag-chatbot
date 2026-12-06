# Proposal: fix-reactagent-tooldescription-args-mism

## Why
End-to-end testing of `POST /chat/stream` uncovered two blocking runtime issues and one observability gap in `rag-chatbot`:
1. `ReActAgent.__init__` calls `self._create_args_schema(desc.arguments)` in `handler/agent/react_agent.py`, which raises `AttributeError: 'ToolDescription' object has no attribute 'arguments'` because `ToolDescription` in `handler/tools/base_tool.py` defines `args: Dict[str, ToolArgument]` and `return_type: str`. Meanwhile, `citation_extractor.py` and `suggested_questions_generator.py` drifted by passing `arguments=[ToolArgument(name=...)]`.
2. Greeting queries such as `"Hello, who are you?"` routed into `_process_domain_query_async` instead of `_process_greeting_query` because `handle_async` checks exact equality `route == "GREETING"` without normalizing casing, whitespace, or markdown/punctuation decoration.
3. During streaming, `/chat/stream` only emits coarse `event: status` strings, making it impossible in Debug Mode to inspect which LLM model, tools, inputs/outputs, and step latencies occurred.

## What Changes
- Align `ReActAgent._convert_to_langchain_tools` and `_create_args_schema` with `ToolDescription.args: Dict[str, ToolArgument]` and `ToolArgument.optional`, and update `handler/tools/citation_extractor.py` and `handler/tools/suggested_questions_generator.py` to match the canonical `ToolDescription` contract in `handler/tools/base_tool.py`.
- Add deterministic route normalization (`_normalize_route`) in `handler/generic_query_handler.py` so greeting router outputs (including lowercase, whitespace, or markdown/punctuation decoration) reliably route to `_process_greeting_query`.
- Add `debug: bool = False` to `QueryRequest` in `api/chat_routes.py`, pass `debug=request.debug` from `stream_query` to `QueryHandler.handle_stream(..., debug: bool = False)`, and bridge real-time `event: trace` (`trace.v1`) frames from `handle_async(..., trace_callback=...)` via an `asyncio.Queue` drained in `handle_stream`.

## Capabilities
- `reactagent-tool-wiring-and-debug-trace`: Canonical `ToolDescription.args` Pydantic schema conversion in `ReActAgent`, normalized greeting routing in `QueryHandler`, and opt-in gated/redacted SSE `trace.v1` telemetry on `POST /chat/stream`.

## System Design Refs & Cross-Repo Contract
- **Wire Contract (`trace.v1`)**: Shared SSE `event: trace` schema (`schema_version: "trace.v1"`) consumed by sibling repository `rag-chatbot-ui` (change `modernize-streaming-status-error-ui`). Changes to `trace.v1` field names or types require coordinated updates across both repositories.

## Impact
- `api/chat_routes.py` (`QueryRequest.debug`, `stream_query` -> `handle_stream` wiring)
- `handler/generic_query_handler.py` (`handle_stream(..., debug=False)`, `handle_async(..., trace_callback=None)`, `_normalize_route`, `asyncio.Queue` + `ContextVar` trace propagation, redaction helper)
- `handler/agent/react_agent.py` (`_convert_to_langchain_tools`, `_create_args_schema`, tool-invocation trace wrapper)
- `handler/agent/langgraph_rag_agent.py` (optional retriever/llm trace emission via active trace callback)
- `config/app.yaml` (`features.debug_trace_enabled: true` for local/dev; code default `False`)
- `handler/tools/citation_extractor.py`, `handler/tools/suggested_questions_generator.py`
- `tests/handler/test_reactagent_and_debug_trace.py`

## Out of Scope
- Persisting execution trace trees in SQLite/Postgres `conversation_history` (deferred).
- Frontend UI rendering changes (handled in `rag-chatbot-ui` change `modernize-streaming-status-error-ui`).

## Dependencies & Assumptions
- `ToolDescription` in `handler/tools/base_tool.py` (`args: Dict[str, ToolArgument]`, `return_type: str`) remains the canonical contract for all `BaseTool` subclasses.
- Existing `status`, `token`, `final`, `error`, and `done` SSE events remain backward-compatible for clients that omit `debug` or set `debug: false`.

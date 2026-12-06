# Proposal: fix-reactagent-tooldescription-args-mism

## Why
End-to-end testing of `/chat/stream` uncovered two blocking runtime issues and one observability gap in `rag-chatbot`:
1. `ReActAgent.__init__` calls `self._create_args_schema(desc.arguments)` in `handler/agent/react_agent.py`, which raises `AttributeError: 'ToolDescription' object has no attribute 'arguments'` because `ToolDescription` in `handler/tools/base_tool.py` defines `args: Dict[str, ToolArgument]` and `return_type: str`. Meanwhile, `citation_extractor.py` and `suggested_questions_generator.py` drifted by passing `arguments=[ToolArgument(name=...)]`.
2. Greeting queries such as `"Hello, who are you?"` routed into `_process_domain_query_async` instead of `_process_greeting_query` because `handle_async` checks exact equality `route == "GREETING"` without normalizing case/whitespace or handling greeting classification reliably.
3. During streaming, `/chat/stream` only emits coarse `event: status` strings, making it impossible to inspect which LLM model, tools, inputs/outputs, and step latencies occurred in Debug Mode.

## What Changes
- Align `ReActAgent._convert_to_langchain_tools` and `_create_args_schema` with `ToolDescription.args: Dict[str, ToolArgument]` and `ToolArgument` fields, and update `citation_extractor.py` and `suggested_questions_generator.py` to match the canonical `ToolDescription` contract in `handler/tools/base_tool.py`.
- Normalize semantic router output in `QueryHandler._route_query` / `handle_async` so greeting queries reliably route to `_process_greeting_query` instead of triggering retrieval.
- Extend `POST /chat/stream` (`ChatRequest`) with `debug: bool = False` and emit structured `event: trace` SSE frames (`trace_id`, `node`, `phase`, `model`, `tool`, `input`, `output`, `duration_ms`, `request_id`) when `debug=True`.

## Capabilities
- `reactagent-tool-wiring-and-debug-trace`: Canonical `ToolDescription.args` Pydantic schema conversion in `ReActAgent`, normalized greeting routing in `QueryHandler`, and opt-in structured SSE `trace` telemetry on `/chat/stream`.

## Impact
- `handler/agent/react_agent.py`
- `handler/tools/citation_extractor.py`, `handler/tools/suggested_questions_generator.py`
- `handler/generic_query_handler.py`
- `app.py` (request model `ChatRequest`)
- Unit/integration tests under `tests/handler/`

## Out of Scope
- Persisting execution trace trees in SQLite/Postgres `conversation_history` (deferred).
- Frontend UI rendering changes (handled in sibling repo `rag-chatbot-ui` change `modernize-streaming-status-error-ui`).

## Dependencies & Assumptions
- `ToolDescription` in `handler/tools/base_tool.py` (`args: Dict[str, ToolArgument]`, `return_type: str`) remains the single canonical contract for all `BaseTool` subclasses.
- Existing `status`, `token`, `final`, `error`, and `done` SSE events remain backward-compatible for clients that omit `debug` or set `debug: false`.

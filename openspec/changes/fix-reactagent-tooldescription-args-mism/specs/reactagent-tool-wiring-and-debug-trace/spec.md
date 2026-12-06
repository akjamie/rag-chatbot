# Specification: reactagent-tool-wiring-and-debug-trace

## Purpose
Ensure `ReActAgent` and all `BaseTool` implementations conform to the canonical `ToolDescription.args` contract, normalize greeting routing in `QueryHandler`, and emit gated, redacted `trace.v1` SSE telemetry on `POST /chat/stream` when `debug=true`.

## ADDED Requirements

### Requirement: Canonical ToolDescription.args Schema Conversion in ReActAgent
`ReActAgent._convert_to_langchain_tools` and `_create_args_schema` MUST consume `ToolDescription.args` (`Dict[str, ToolArgument]`), and all `BaseTool` subclasses (`CitationExtractor`, `SuggestedQuestionsGenerator`, `DocumentRetriever`, `ResponseCritic`, `ResponseFormatter`, `TavilyWebSearch`) MUST define `ToolDescription` using `args` and `return_type`.

#### Scenario: ReActAgent initializes enabled tools without AttributeError
- **GIVEN** a `CommonConfig` with `document_retriever` and other enabled `BaseTool` instances whose `description` uses `args: Dict[str, ToolArgument]`
- **WHEN** `ReActAgent(llm, config)` constructs LangChain `Tool` wrappers
- **THEN** `_convert_to_langchain_tools` converts every enabled tool using `desc.args` and `ToolArgument.optional` without raising `AttributeError`

**Acceptance criteria**
- [ ] AC1: `ReActAgent(llm, config)` initializes its wired `BaseTool` instances (`DocumentRetriever`, `TavilyWebSearch` when enabled) using `desc.args` without raising `AttributeError: 'ToolDescription' object has no attribute 'arguments'` (test: tests/handler/test_reactagent_and_debug_trace.py)
- [ ] AC2: Accessing `.description` on `CitationExtractor` and `SuggestedQuestionsGenerator` returns a `ToolDescription` with `args` (`Dict[str, ToolArgument]`) and `return_type` without raising `TypeError` (test: tests/handler/test_reactagent_and_debug_trace.py)

### Requirement: Normalized Greeting Routing in QueryHandler
`QueryHandler._route_query` and `QueryHandler.handle_async` MUST normalize semantic router outputs (stripping whitespace, case, and surrounding markdown/punctuation decoration) so greeting inputs route to `_process_greeting_query` instead of triggering domain retrieval.

#### Scenario: Greeting input routes to greeting handler across realistic router outputs
- **GIVEN** a user input `"Hello, who are you?"` and a router LLM response such as `"greeting"`, `"**GREETING**"`, ``"`GREETING`"``, `"GREETING."`, or `"GREETING: yes"`
- **WHEN** `QueryHandler.handle_async` processes the query
- **THEN** `_normalize_route` resolves the route to `"GREETING"`, invokes `_process_greeting_query`, and skips `_process_domain_query_async`

**Acceptance criteria**
- [ ] AC3: `QueryHandler.handle_async` routes lowercase, mixed-case, whitespace-padded, and decorated (`**GREETING**`, `` `GREETING` ``, `GREETING.`, `GREETING: yes`) router outputs to `_process_greeting_query` and skips domain retrieval (test: tests/handler/test_reactagent_and_debug_trace.py)

### Requirement: Opt-In Gated & Redacted SSE Debug Trace Events (`trace.v1`)
`QueryRequest` in `api/chat_routes.py` MUST accept `debug: bool = False`, `stream_query` MUST pass `debug` to `QueryHandler.handle_stream`, and `handle_stream` MUST drain real-time `event: trace` (`schema_version: "trace.v1"`) frames from an `asyncio.Queue` bridged to `handle_async` only when `debug=True` and server-side debug tracing is enabled.

#### Scenario: Debug stream emits trace.v1 frames while non-debug stream omits them
- **GIVEN** a `POST /chat/stream` request with server debug tracing enabled
- **WHEN** `debug` is `true`
- **THEN** the SSE stream emits real-time `event: trace` (`schema_version: "trace.v1"`) frames with `trace_id`, `node`, `phase`, `model`/`tool`, redacted/truncated `input` and `output`, `duration_ms`, and `request_id`
- **WHEN** `debug` is `false`, omitted, or disabled server-side
- **THEN** the SSE stream emits zero `event: trace` frames and preserves existing `status`, `token`, `final`, `error`, and `done` events

#### Scenario: Debug stream emits terminal error trace frame before sanitized error event
- **GIVEN** a `POST /chat/stream` request with `debug: true` where an exception occurs during execution
- **WHEN** `handle_stream` handles the exception
- **THEN** it emits an `event: trace` frame with `node: "error"`, `phase: "error"`, all required `trace.v1` fields, and redacted error details in `output` before emitting the sanitized `event: error` and `event: done` frames

**Acceptance criteria**
- [ ] AC4: `/chat/stream` with `QueryRequest.debug=True` emits `event: trace` (`schema_version: "trace.v1"`) frames for `router`, `retriever`/`llm` with `trace_id`, `duration_ms`, and redacted/truncated `input`/`output` (test: tests/handler/test_reactagent_and_debug_trace.py)
- [ ] AC5: `/chat/stream` with `debug=False`, omitted, or server-side `debug_trace_enabled=False` emits zero `event: trace` frames (test: tests/handler/test_reactagent_and_debug_trace.py)
- [ ] AC6: On streaming exception with `debug=True`, `/chat/stream` emits a schema-compliant `event: trace` (`node: "error"`, `phase: "error"`) frame before the sanitized `event: error` frame (test: tests/handler/test_reactagent_and_debug_trace.py)

## Constraints & NFRs
- Trace `input`/`output` previews MUST redact secret/token keys, Bearer tokens, and PII patterns, and truncate strings to 500 characters.
- `features.debug_trace_enabled` MUST default to `False` (fail-closed) when omitted from configuration.
- User-facing `event: error` payloads MUST remain sanitized regardless of `debug`.

## Out of Scope
- Persisting trace trees into `conversation_history` database tables.

## Test Strategy
- Unit and FastAPI `TestClient` SSE streaming tests in `tests/handler/test_reactagent_and_debug_trace.py`, plus full `pytest tests -v` regression suite.

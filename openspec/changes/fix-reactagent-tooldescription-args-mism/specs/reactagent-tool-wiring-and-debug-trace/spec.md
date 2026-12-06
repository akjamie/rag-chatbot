# Specification: reactagent-tool-wiring-and-debug-trace

## Purpose
Ensure `ReActAgent` and all `BaseTool` implementations conform to the canonical `ToolDescription.args` contract, normalize greeting routing in `QueryHandler`, and emit opt-in structured SSE `event: trace` telemetry on `POST /chat/stream` when `debug=true`.

## ADDED Requirements

### Requirement: Canonical ToolDescription.args Schema Conversion in ReActAgent
`ReActAgent._convert_to_langchain_tools` and `_create_args_schema` MUST consume `ToolDescription.args` (`Dict[str, ToolArgument]`), and all `BaseTool` subclasses (`CitationExtractor`, `SuggestedQuestionsGenerator`, `DocumentRetriever`, `ResponseCritic`, `ResponseFormatter`, `TavilyWebSearch`) MUST define `ToolDescription` using `args` and `return_type`.

#### Scenario: ReActAgent initializes enabled tools without AttributeError
- **GIVEN** a `CommonConfig` with `document_retriever` and other enabled `BaseTool` instances whose `description` uses `args: Dict[str, ToolArgument]`
- **WHEN** `ReActAgent(llm, config)` constructs LangChain `Tool` wrappers
- **THEN** `_convert_to_langchain_tools` converts every enabled tool using `desc.args` and `ToolArgument.optional` without raising `AttributeError`

**Acceptance criteria**
- [ ] AC1: `ReActAgent(llm, config)` initializes all enabled `BaseTool` instances using `desc.args` without raising `AttributeError: 'ToolDescription' object has no attribute 'arguments'` (test: tests/handler/test_reactagent_and_debug_trace.py)
- [ ] AC2: `CitationExtractor.description` and `SuggestedQuestionsGenerator.description` return `ToolDescription` with `args` (`Dict[str, ToolArgument]`) and `return_type` (test: tests/handler/test_reactagent_and_debug_trace.py)

### Requirement: Normalized Greeting Routing in QueryHandler
`QueryHandler._route_query` and `QueryHandler.handle_async` MUST normalize semantic router outputs (case/whitespace) so greeting inputs route to `_process_greeting_query` instead of triggering domain retrieval.

#### Scenario: Greeting input routes to greeting handler
- **GIVEN** a user input `"Hello, who are you?"` and a router LLM response containing `"greeting"` (any casing or surrounding whitespace)
- **WHEN** `QueryHandler.handle_async` processes the query
- **THEN** it routes to `_process_greeting_query` and does not invoke `_process_domain_query_async`

**Acceptance criteria**
- [ ] AC3: `QueryHandler.handle_async` routes lowercase/mixed-case/whitespace `"greeting"` router outputs to `_process_greeting_query` and skips domain retrieval (test: tests/handler/test_reactagent_and_debug_trace.py)

### Requirement: Opt-In Structured SSE Debug Trace Events
`POST /chat/stream` MUST accept `debug: bool = False` in `ChatRequest` and emit structured `event: trace` SSE frames (with `trace_id`, `node`, `phase`, `model`, `tool`, `input`, `output`, `duration_ms`, `request_id`) only when `debug=True`.

#### Scenario: Debug stream emits trace events while non-debug stream omits them
- **GIVEN** a `POST /chat/stream` request
- **WHEN** `debug` is `true`
- **THEN** the SSE stream emits `event: trace` frames for routing, tool/retrieval, and generation/error steps with `duration_ms` and model/tool metadata
- **WHEN** `debug` is `false` or omitted
- **THEN** the SSE stream emits zero `event: trace` frames and preserves existing `status`, `token`, `final`, `error`, and `done` events

**Acceptance criteria**
- [ ] AC4: `/chat/stream` with `debug: true` emits valid `event: trace` JSON frames including `node`, `phase`, `model`/`tool`, `input`, `output`, and `duration_ms` (test: tests/handler/test_reactagent_and_debug_trace.py)
- [ ] AC5: `/chat/stream` with `debug: false` or omitted emits no `event: trace` frames (test: tests/handler/test_reactagent_and_debug_trace.py)

## Constraints & NFRs
- Trace `input`/`output` previews MUST be bounded/truncated so SSE frames remain lightweight.
- User-facing `event: error` payloads MUST remain sanitized regardless of `debug`.

## Out of Scope
- Persisting trace trees into `conversation_history` database tables.

## Test Strategy
- Unit and FastAPI `TestClient` SSE streaming tests in `tests/handler/test_reactagent_and_debug_trace.py`, plus full `pytest tests -v` regression suite.

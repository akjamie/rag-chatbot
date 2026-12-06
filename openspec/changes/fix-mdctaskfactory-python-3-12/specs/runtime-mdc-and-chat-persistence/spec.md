# Specification: runtime-mdc-and-chat-persistence

## Purpose
Ensure Python 3.12 `asyncio.create_task(..., context=...)` compatibility in `MDCTaskFactory`, non-null `request_id`/`session_id` generation in `api/chat_routes.py`, and valid enablement checking in `SuggestedQuestionsGenerator.run`.

## ADDED Requirements

### Requirement: Python 3.12 Context-Aware MDCTaskFactory
`MDCTaskFactory.create_task` MUST accept `context=None` and `**kwargs` so Python 3.12 `asyncio.create_task` calls with `context` succeed and preserve MDC context.

#### Scenario: Creating a task with context kwarg succeeds
- **GIVEN** an active asyncio event loop using `MDCTaskFactory.create_task`
- **WHEN** `asyncio.create_task(coro(), context=copy_context())` is called
- **THEN** the task is created and executes without raising `TypeError`

**Acceptance criteria**
- [ ] AC1: `MDCTaskFactory.create_task` accepts `context=...` and extra kwargs without raising `TypeError` and runs the coroutine to completion (test: tests/handler/test_runtime_mdc_and_chat_routes.py)

### Requirement: Fallback Request and Session ID Generation in Chat Routes
`process_query` and `stream_query` in `api/chat_routes.py` MUST generate non-empty `request_id` and `session_id` via `get_id()` when `X-Request-Id` or `X-Session-Id` headers are omitted or empty, passing them to `QueryHandler` and echoing them in response headers.

#### Scenario: Stream request without X-Request-Id or X-Session-Id receives generated IDs
- **GIVEN** a `POST /stream` request with `X-User-Id` and no `X-Request-Id` or `X-Session-Id`
- **WHEN** `stream_query` invokes `QueryHandler.handle_stream`
- **THEN** non-empty `request_id` and `session_id` strings are passed to `handle_stream` and returned in `X-Request-Id` and `X-Session-Id` headers

**Acceptance criteria**
- [ ] AC2: `stream_query` and `process_query` generate non-empty `request_id` and `session_id` when omitted and return them in `X-Request-Id` / `X-Session-Id` headers (test: tests/handler/test_runtime_mdc_and_chat_routes.py)

### Requirement: SuggestedQuestionsGenerator Enablement Check
`SuggestedQuestionsGenerator.run` and `ReActAgent._create_query_response` MUST evaluate `is_enabled()` (falling back to `self.enabled` or boolean attribute if explicitly set in mocks) so configured instances respect enable/disable flags without raising `AttributeError`.

#### Scenario: Configured SuggestedQuestionsGenerator respects enabled and disabled config
- **GIVEN** a `SuggestedQuestionsGenerator(llm, config)` initialized via `CommonConfig`
- **WHEN** `config.get_query_config(...)` returns `True` and `run(QuestionContext(...))` is called
- **THEN** it invokes the LLM and returns generated questions without raising `AttributeError`
- **WHEN** `config.get_query_config(...)` returns `False` and `run(QuestionContext(...))` is called
- **THEN** it short-circuits and returns `[]` without invoking the LLM

**Acceptance criteria**
- [ ] AC3: `SuggestedQuestionsGenerator(llm, config).run(...)` calls `is_enabled()` (short-circuiting to `[]` when disabled, returning questions when enabled) and `ReActAgent._create_query_response` respects `is_enabled()` (test: tests/handler/test_runtime_mdc_and_chat_routes.py)

### Requirement: Non-Blocking ReActAgent Post-Processing
`ReActAgent.process_query` MUST offload `_create_query_response` via `asyncio.to_thread` so synchronous citation extraction and follow-up question generation do not block the event loop.

#### Scenario: process_query offloads _create_query_response to worker thread
- **GIVEN** an async `ReActAgent.process_query` invocation
- **WHEN** `agent_executor.ainvoke` completes
- **THEN** `_create_query_response` executes via `asyncio.to_thread` and returns a valid `QueryResponse`

**Acceptance criteria**
- [ ] AC4: `ReActAgent.process_query` offloads `_create_query_response` via `asyncio.to_thread` and returns the resulting `QueryResponse` (test: tests/handler/test_runtime_mdc_and_chat_routes.py)

## Constraints & NFRs
- Preserves existing `SuggestedQuestionsGenerator.__new__` unit tests that set `.enabled = True`.

## Out of Scope
- Database schema changes to `conversation_history`.

## Test Strategy
- Unit and FastAPI `TestClient` tests in `tests/handler/test_runtime_mdc_and_chat_routes.py` plus full `pytest tests -v`.

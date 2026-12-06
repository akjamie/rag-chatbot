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
`SuggestedQuestionsGenerator.run` MUST check `self.is_enabled` (falling back to `self.enabled` if explicitly set) so configured instances do not raise `AttributeError`.

#### Scenario: Configured SuggestedQuestionsGenerator runs without AttributeError
- **GIVEN** a `SuggestedQuestionsGenerator(llm, config)` initialized via `CommonConfig`
- **WHEN** `run(QuestionContext(...))` is called
- **THEN** it checks enablement via `is_enabled` without raising `AttributeError: 'SuggestedQuestionsGenerator' object has no attribute 'enabled'`

**Acceptance criteria**
- [ ] AC3: `SuggestedQuestionsGenerator(llm, config).run(QuestionContext(...))` executes without raising `AttributeError` on `enabled` (test: tests/handler/test_runtime_mdc_and_chat_routes.py)

## Constraints & NFRs
- Preserves existing `SuggestedQuestionsGenerator.__new__` unit tests that set `.enabled = True`.

## Out of Scope
- Database schema changes to `conversation_history`.

## Test Strategy
- Unit and FastAPI `TestClient` tests in `tests/handler/test_runtime_mdc_and_chat_routes.py` plus full `pytest tests -v`.

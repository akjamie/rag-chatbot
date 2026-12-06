# Proposal: fix-mdctaskfactory-python-3-12

## Why
End-to-end testing of `rag-chatbot` after merging PR #23 and PR #26 uncovered three runtime bugs blocking full E2E chat and persistence:
1. `MDCTaskFactory.create_task(loop, coro, *, name=None)` in `utils/async_mdc.py` does not accept the `context=` keyword argument passed by Python 3.12 / LangChain `asyncio.create_task`, causing domain query execution to fail with `TypeError: MDCTaskFactory.create_task() got an unexpected keyword argument 'context'`.
2. `process_query` and `stream_query` in `api/chat_routes.py` pass `x_request_id=None` and empty/None `x_session_id` through to `save_conversation`, causing PostgreSQL `NotNullViolation` on `conversation_history.request_id` and failing `/chat/stream` with `persisted: false`.
3. `SuggestedQuestionsGenerator.run` in `handler/tools/suggested_questions_generator.py` checks `self.enabled`, which does not exist on `BaseTool` (`is_enabled`), skipping follow-up question generation with `AttributeError`.

## What Changes
- Update `MDCTaskFactory.create_task` in `utils/async_mdc.py` to accept `context=None` and `**kwargs`, forwarding `context` to `asyncio.Task` when non-None.
- Generate fallback `request_id = x_request_id or get_id()` and `session_id = x_session_id or get_id()` in `api/chat_routes.py` (`process_query` and `stream_query`) and return them in response headers.
- Update `SuggestedQuestionsGenerator.run` in `handler/tools/suggested_questions_generator.py` to check `self.enabled if hasattr(self, "enabled") else self.is_enabled`.

## Capabilities
- `runtime-mdc-and-chat-persistence`: Python 3.12 `MDCTaskFactory` context compatibility, automatic `request_id`/`session_id` generation in chat routes, and `SuggestedQuestionsGenerator` enablement check.

## Impact
- `utils/async_mdc.py`
- `api/chat_routes.py`
- `handler/tools/suggested_questions_generator.py`
- `tests/handler/test_runtime_mdc_and_chat_routes.py`

## Out of Scope
- Frontend UI changes (handled in `rag-chatbot-ui`).

## Dependencies & Assumptions
- `get_id()` in `utils/id_util.py` generates unique string IDs suitable for `request_id` and `session_id`.

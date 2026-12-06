# Tasks: fix-mdctaskfactory-python-3-12

- [x] 1.1 [TEST] Write failing tests for AC1 (`MDCTaskFactory.create_task` with `context`), AC2 (`stream_query`/`process_query` fallback `request_id`/`session_id`), AC3 (`SuggestedQuestionsGenerator.is_enabled()` enabled/disabled + `ReActAgent` call site), and AC4 (`ReActAgent.process_query` `asyncio.to_thread` offload) (`tests/handler/test_runtime_mdc_and_chat_routes.py`).
  - verify: `.\venv\Scripts\python.exe -m pytest tests/handler/test_runtime_mdc_and_chat_routes.py -v` -> `3 failed` (TypeError, AssertionError, AttributeError)
- [x] 1.2 [IMPL] Update `utils/async_mdc.py`, `api/chat_routes.py`, `handler/tools/suggested_questions_generator.py`, and `handler/agent/react_agent.py` to satisfy AC1–AC4 (`tests/handler/test_runtime_mdc_and_chat_routes.py`).
  - evidence: `.\venv\Scripts\python.exe -m pytest tests/handler/test_runtime_mdc_and_chat_routes.py -v` -> `4 passed`
  - regression: `.\venv\Scripts\python.exe -m pytest tests -v --tb=short` -> `77 passed, 6 warnings in 9.63s`

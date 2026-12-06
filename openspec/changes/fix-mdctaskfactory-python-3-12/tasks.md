# Tasks: fix-mdctaskfactory-python-3-12

- [x] 1.1 [TEST] Write failing tests for AC1 (`MDCTaskFactory.create_task` with `context`), AC2 (`stream_query`/`process_query` fallback `request_id`/`session_id`), and AC3 (`SuggestedQuestionsGenerator` `is_enabled`) in `tests/handler/test_runtime_mdc_and_chat_routes.py`.
  - verify: `.\venv\Scripts\python.exe -m pytest tests/handler/test_runtime_mdc_and_chat_routes.py -v` -> `3 failed` (TypeError, AssertionError, AttributeError)
- [x] 1.2 [IMPL] Update `utils/async_mdc.py`, `api/chat_routes.py`, and `handler/tools/suggested_questions_generator.py` to make all tests pass.
  - evidence: `.\venv\Scripts\python.exe -m pytest tests/handler/test_runtime_mdc_and_chat_routes.py -v` -> `3 passed`
- [x] 1.3 [VERIFY] Run full `.\venv\Scripts\python.exe -m pytest tests -v --tb=short` and `asdlc verify fix-mdctaskfactory-python-3-12`.
  - regression: `.\venv\Scripts\python.exe -m pytest tests -v --tb=short` -> `76 passed, 6 warnings in 9.49s`

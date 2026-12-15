# Tasks: enum-validated-user-preferences-slot-aft

- [x] Add `UserPreferences` Pydantic enum model and `build_user_preferences_slot` in `api/chat_routes.py` / `handler/agent/react_agent.py` (verified: `pytest tests/handler/test_user_preferences_slot.py` -> passed).
- [x] Wire `preferences` from `api/chat_routes.py` -> `GenericQueryHandler` -> `ReActAgent.process_query` into the sandboxed `<user_preferences>` slot after the core System Prompt (verified: `pytest tests/handler/test_user_preferences_slot.py` -> passed).
- [x] [TEST] Add unit tests in `tests/handler/test_user_preferences_slot.py` verifying enum validation and `<user_preferences>` slot assembly (verified: `pytest` full suite).

# Tasks: switch-default-llm-chatllm-models

- [x] 1.1 [TEST] Write failing tests for AC1 (`ChatQwenCompatible` sync/async/stop/missing-key) and AC2 (`CommonConfig` `get_model("llm"|"chatllm")` resolving `qwen3.8-flash` from `config/app.yaml`) (`tests/config/test_qwen_provider.py`).
  - verify: `.\venv\Scripts\python.exe -m pytest tests/config/test_qwen_provider.py -v` -> `2 failed` (`ModuleNotFoundError: No module named 'utils.qwen_chat'`)
- [x] 1.2 [IMPL] Create `utils/qwen_chat.py`, add `type == "qwen"` in `config/common_settings.py`, and update `config/app.yaml` to `type: "qwen"`, `model: "qwen3.8-flash"` (`tests/config/test_qwen_provider.py`).
  - evidence: `.\venv\Scripts\python.exe -m pytest tests/config/test_qwen_provider.py -v` -> `2 passed`
  - regression: `.\venv\Scripts\python.exe -m pytest tests -v --tb=short` -> `79 passed, 6 warnings in 11.50s`

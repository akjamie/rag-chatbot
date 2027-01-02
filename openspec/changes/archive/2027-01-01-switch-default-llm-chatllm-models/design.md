# Technical Design: switch-default-llm-chatllm-models

## Architecture & Component Interaction

```mermaid
flowchart LR
    YAML["config/app.yaml (type: qwen, model: qwen3.8-flash)"] --> Cfg["CommonConfig._get_llm_model / _get_chatllm_model"]
    Env["DASHSCOPE_API_KEY / DASHSCOPE_BASE_URL"] --> Qwen["ChatQwenCompatible (BaseChatModel)"]
    Cfg --> Qwen
    Qwen -->|POST /compatible-mode/v1/chat/completions| DS["Alibaba DashScope API"]
```

## Interface Contracts & Schemas
- `ChatQwenCompatible(BaseChatModel)` (`utils/qwen_chat.py`):
  - Fields: `model: str = "qwen3.8-flash"`, `temperature: float = 0.85`, `base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"`, `api_key: Optional[str] = None`, `timeout: float = 60.0`, `enable_thinking: bool = False`.
  - `_llm_type`: `"qwen-compatible"`.
  - Message mapping: `SystemMessage` -> `system`, `HumanMessage` -> `user`, `AIMessage` -> `assistant` (via `extract_text_content`).
  - Supports `stop` sequences passed from LangChain `AgentExecutor` / `ReActAgent`.
  - Reuses module-level or instance-scoped `httpx.Client` / `httpx.AsyncClient` rather than recreating clients unnecessarily, and raises `ValueError` with sanitized status/message if `DASHSCOPE_API_KEY` is missing or HTTP status >= 400.

## Security & Operational NFRs
- Reads `DASHSCOPE_API_KEY` from environment only; never logs or hardcodes API keys.
- Preserves `requirements.txt` dependency pins (`tests/config/test_dependencies.py`).

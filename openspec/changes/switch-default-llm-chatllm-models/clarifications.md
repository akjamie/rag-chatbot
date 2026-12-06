# Clarifications: switch-default-llm-chatllm-models

## Settled decisions
1. **Target Model & Provider**: Switch `app.models.llm` and `app.models.chatllm` in `config/app.yaml` to `type: "qwen"` and `model: "qwen3.8-flash"`.
2. **DashScope Transport**: Use DashScope's OpenAI-compatible HTTP endpoint (`https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions`, overridable via `DASHSCOPE_BASE_URL` or config `base_url`) authenticated via `DASHSCOPE_API_KEY` with a lightweight `BaseChatModel` adapter (`utils/qwen_chat.py`) using `httpx` (already pinned in `requirements.txt`, avoiding new dependencies).
3. **Thinking Mode**: Default `enable_thinking: False` for fast, deterministic routing, ReAct tool calling, and RAG synthesis.

## Open questions
None.

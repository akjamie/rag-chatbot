# Proposal: switch-default-llm-chatllm-models

## Why
The Gemini Free Tier daily quota (`20 req/day` on `gemini-4-hydrogen`) blocks end-to-end RAG testing with `429 RESOURCE_EXHAUSTED`. Switching the default `llm` and `chatllm` models to Alibaba Cloud Model Studio's economical `qwen3.8-flash` (using the configured `DASHSCOPE_API_KEY`) unblocks high-throughput chat, routing, tool calling, and RAG synthesis. `CommonConfig._get_llm_model` and `_get_chatllm_model` do not yet support `type: "qwen"`.

## What Changes
- Add `ChatQwenCompatible(BaseChatModel)` in `utils/qwen_chat.py` calling DashScope's compatible-mode `/chat/completions` endpoint via `httpx.Client` / `httpx.AsyncClient` (supporting sync `_generate`, async `_agenerate`, `stop` sequences, `temperature`, and `enable_thinking: False`).
- Add `model_type == "qwen"` branches in `CommonConfig._get_llm_model` and `CommonConfig._get_chatllm_model` (`config/common_settings.py`).
- Update `app.models.llm` and `app.models.chatllm` in `config/app.yaml` to `type: "qwen"`, `model: "qwen3.8-flash"`.

## Capabilities
- `qwen-provider-config`: `ChatQwenCompatible` LangChain `BaseChatModel` adapter and `CommonConfig` `type: "qwen"` wiring for `qwen3.8-flash`.

## Impact
- `utils/qwen_chat.py` (new)
- `config/common_settings.py`
- `config/app.yaml`
- `tests/config/test_qwen_provider.py` (new)

## Out of Scope
- Changing embedding or reranker models.

## Dependencies & Assumptions
- `DASHSCOPE_API_KEY` is provided via environment / `.env`.
- `httpx` and `langchain-core` remain pinned in `requirements.txt` without adding `openai` or `langchain-openai`.

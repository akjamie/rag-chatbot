# Specification: qwen-provider-config

## Purpose
Support `type: "qwen"` in `CommonConfig` using a DashScope compatible-mode `BaseChatModel` adapter (`ChatQwenCompatible`) and configure `qwen3.8-flash` as the default `llm` and `chatllm` model in `config/app.yaml`.

## ADDED Requirements

### Requirement: DashScope Compatible-Mode ChatQwenCompatible Adapter
`ChatQwenCompatible` in `utils/qwen_chat.py` MUST implement LangChain `BaseChatModel` (`_generate` and `_agenerate`) against DashScope's compatible-mode `/chat/completions` endpoint, converting LangChain messages, forwarding `stop` and `enable_thinking`, and failing fast when `DASHSCOPE_API_KEY` is missing.

#### Scenario: ChatQwenCompatible invokes DashScope compatible-mode and returns AIMessage
- **GIVEN** `DASHSCOPE_API_KEY` is set and a `ChatQwenCompatible(model="qwen3.8-flash")` instance
- **WHEN** `invoke([HumanMessage(content="Reply OK")])` or `ainvoke(...)` is called
- **THEN** it posts `{"model": "qwen3.8-flash", "messages": [...], "enable_thinking": false}` with `Bearer <key>` and returns an `AIMessage` with the assistant text

**Acceptance criteria**
- [ ] AC1: `ChatQwenCompatible` supports sync `invoke` and async `ainvoke` with message-role mapping, `stop` forwarding, `enable_thinking=False`, and raises `ValueError` when `DASHSCOPE_API_KEY` is missing (test: tests/config/test_qwen_provider.py)

### Requirement: CommonConfig Qwen Provider & Default Model Wiring
`CommonConfig._get_llm_model` and `CommonConfig._get_chatllm_model` MUST return `ChatQwenCompatible` when `type == "qwen"`, and `config/app.yaml` MUST set `llm` and `chatllm` to `type: "qwen"` and `model: "qwen3.8-flash"`.

#### Scenario: CommonConfig resolves qwen3.8-flash from app.yaml
- **GIVEN** `config/app.yaml` configures `app.models.llm` and `app.models.chatllm` with `type: "qwen"` and `model: "qwen3.8-flash"`
- **WHEN** `CommonConfig().get_model("llm")` and `CommonConfig().get_model("chatllm")` are called
- **THEN** both return `ChatQwenCompatible` instances configured with `model="qwen3.8-flash"`

**Acceptance criteria**
- [ ] AC2: `CommonConfig().get_model("llm")` and `CommonConfig().get_model("chatllm")` return `ChatQwenCompatible(model="qwen3.8-flash")` from `config/app.yaml` (test: tests/config/test_qwen_provider.py)

## Constraints & NFRs
- Never hardcode or log `DASHSCOPE_API_KEY`.
- Preserve all pinned versions in `requirements.txt`.

## Out of Scope
- Changing embedding or reranker models.

## Test Strategy
- Mocked sync/async HTTP tests and `CommonConfig` wiring tests in `tests/config/test_qwen_provider.py`, plus full `pytest tests -v`.

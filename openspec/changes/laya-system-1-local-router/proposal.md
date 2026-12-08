# Proposal: laya-system-1-local-router

## Why
Currently `QueryHandler._route_query` invokes the online System 2 LLM (`self.llm`) on every single user message—even simple greetings like `"hi"` or `"你好"`—incurring unnecessary API latency and cost. Introducing **Laya** (`convaiinnovations/laya`), a non-autoregressive System 1 decision model, directly in-process offloads intent routing (`GREETING` vs `DOMAIN_QUERY`) to a local, zero-API-cost model with calibrated confidence scores and automatic System 2 fallback.

## What Changes
- Resolve the `transformers` dependency conflict in `requirements.txt` by upgrading `FlagEmbedding>=1.4.2` and `langchain-huggingface==1.3.0`, and adding `laya>=0.5.12` so all offline models run in a single unified `venv`.
- Add `LayaSystem1Router` (`utils/laya_router.py`) wrapping `laya.Router` in-process with lazy/preloaded initialization, confidence gating, and graceful fallback.
- Add `app.models.router` configuration in `config/app.yaml` and `CommonConfig.get_router_config()` in `config/common_settings.py` (defaulting to `enabled: false` when omitted).
- Wire `LayaSystem1Router` into `QueryHandler._route_query` (`handler/generic_query_handler.py`) with System 2 fallback and `trace.v1` `router` model/confidence attribution.

## Capabilities
- `laya-system-1-router`: In-process Laya System 1 routing (`LayaSystem1Router`), confidence-gated System 2 escalation, and `trace.v1` attribution.

## Impact
- `requirements.txt`
- `tests/config/test_dependencies.py`
- `utils/laya_router.py` (new)
- `config/common_settings.py`
- `config/app.yaml`
- `app.py`
- `handler/generic_query_handler.py`
- `handler/tools/document_retriever.py`
- `tests/handler/test_laya_system1_router.py` (new)
- `tests/handler/test_reranker.py`
- `eval/laya_greeting_eval.py` (new)
- `eval/data/greeting_router_eval.jsonl` (new)
- `openspec/changes/archive/2026-12-06-establish-eval-and-observability/review.md`
- `openspec/changes/archive/2026-12-06-fix-gemini-content-blocks/review.md`
- `openspec/changes/archive/2026-12-06-lightrag-multihop-graph-benchmark/review.md`
- `openspec/changes/archive/2026-12-06-update-dependencies-get-related-libs/review.md`
- `openspec/changes/establish-eval-and-observability/review.md`
- `openspec/changes/fix-gemini-content-blocks/review.md`
- `openspec/changes/lightrag-multihop-graph-benchmark/review.md`
- `openspec/changes/update-dependencies-get-related-libs/review.md`
- `.agents/skills/asdlc-impl-review/SKILL.md`
- `.agents/skills/asdlc-pr/SKILL.md`
- `.agents/skills/asdlc-spec-review/SKILL.md`
- `.agents/workflows/asdlc-apply.md`
- `AGENTS.md`

## Out of Scope
- Replacing System 2 prose generation (`_handle_greeting` / `ReActAgent`).

## Dependencies & Assumptions
- `FlagEmbedding>=1.4.2`, `langchain-huggingface==1.3.0`, `transformers>=5.17`, `torch>=2.6`, and `laya>=0.5.12` coexist cleanly in the primary `rag-chatbot/venv`.
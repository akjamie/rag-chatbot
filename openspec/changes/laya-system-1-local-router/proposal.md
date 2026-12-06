# Proposal: laya-system-1-local-router

## Why
Currently `QueryHandler._route_query` invokes the online System 2 LLM (`self.llm`) on every single user message—even simple greetings like `"hi"` or `"你好"`—incurring unnecessary API latency and cost. Introducing **Laya** (`convaiinnovations/laya`), a non-autoregressive System 1 decision model, offloads intent routing (`GREETING` vs `DOMAIN_QUERY`) to a local, zero-API-cost model with calibrated confidence scores and automatic System 2 fallback.

## What Changes
- Add a standalone FastAPI System 1 sidecar (`laya_service.py`) using `laya.Router(preload=True)` exposing `GET /health` and `POST /route`.
- Add `LayaSystem1Client` (`utils/laya_router.py`) using `httpx.Client` to query the sidecar with configurable timeout and confidence threshold.
- Add `app.models.router` configuration in `config/app.yaml` and `CommonConfig.get_router_config()` in `config/common_settings.py` (defaulting to `enabled: false` when omitted).
- Wire `LayaSystem1Client` into `QueryHandler._route_query` (`handler/generic_query_handler.py`) with System 2 fallback and `trace.v1` `router` model/confidence attribution.

## Capabilities
- `laya-system-1-router`: Local Laya System 1 routing sidecar, `LayaSystem1Client`, confidence-gated System 2 escalation, and `trace.v1` attribution.

## Impact
- `laya_service.py` (new)
- `utils/laya_router.py` (new)
- `config/common_settings.py`
- `config/app.yaml`
- `handler/generic_query_handler.py`
- `tests/handler/test_laya_system1_router.py` (new)

## Out of Scope
- Replacing System 2 prose generation (`_handle_greeting` / `ReActAgent`).

## Dependencies & Assumptions
- `laya[serve]` runs in an isolated Python environment (`.venv-laya`) to avoid `transformers>=5.17` conflicts with `rag-chatbot/venv`'s pinned `transformers==4.44.2`.

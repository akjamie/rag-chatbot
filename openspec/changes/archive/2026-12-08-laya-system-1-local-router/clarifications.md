# Clarifications: laya-system-1-local-router

## Settled decisions
1. **Deployment Topology**: Run `laya[serve]` (`0.5.12`) in an isolated `.venv-laya` sidecar (`laya_service.py` on `http://127.0.0.1:8002`) rather than inside `rag-chatbot/venv`, because `laya` requires `transformers>=5.17` (via `vegaml`) which conflicts with `rag-chatbot/venv`'s pinned `transformers==4.44.2` (`FlagEmbedding` / `sentence-transformers`).
2. **Confidence Gating & Fallback**: `QueryHandler._route_query` calls `LayaSystem1Client.classify(user_input)` when `router.enabled` is `True`. If `confidence >= confidence_threshold` (default `0.65`), return the Laya decision (`GREETING` | `DOMAIN_QUERY`) with zero System 2 LLM cost; if below threshold or sidecar unavailable, fall back cleanly to System 2 (`self.llm`).
3. **Trace Observability**: `event: trace` (`node: "router"`) records `model: "laya-system1"` and `confidence` when Laya handles routing.

## Open questions
None.

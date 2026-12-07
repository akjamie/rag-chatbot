# Design: laya-system-1-local-router

## Overview
Load `laya.Router` (`convaiinnovations/laya`) directly in-process via `LayaSystem1Router` (`utils/laya_router.py`), matching how `rag-chatbot` loads its other offline models (`CrossEncoder`, `FlagReranker`, `HuggingFaceEmbeddings`).

## Dependency Resolution
- `FlagEmbedding==1.3.2` previously pinned `transformers==4.44.2`, blocking `laya>=0.5.12` (`vegaml>=0.20.0` requires `transformers>=5.17`).
- Upgrading to `FlagEmbedding>=1.4.2`, `langchain-huggingface==1.3.0`, `torch>=2.6`, and `transformers==5.26.0` resolves all conflicts in the single `rag-chatbot/venv`.

## Runtime Flow
1. `QueryHandler._route_query` calls `LayaSystem1Router.classify(user_input)` when `app.models.router.enabled` is `True`.
2. `LayaSystem1Router` lazy-loads (or preloads if `preload: true`) `laya.Router` and runs `router.predict({"message": user_input}, ROUTE_QUESTIONS)`.
3. If `choice in ("GREETING", "DOMAIN_QUERY")` and `confidence >= confidence_threshold`, it returns `LayaRouteResult` and `QueryHandler` skips System 2 LLM (`self.llm.invoke`), recording `model="laya-system1"` and `confidence` in `trace.v1`.
4. Otherwise (low confidence or model load/inference error), it returns `None` and `QueryHandler` falls back seamlessly to System 2 LLM.

# Proposal: Adaptive-RAG Routing, Zero-LLM CRAG, Bounded Multi-Hop, and ACL Pre-Filtering

## Why
Currently `LangGraphRAGAgent` runs the same `retrieve -> generate -> postprocess` path for every query regardless of complexity, lacks a zero-LLM CRAG quality gate to catch irrelevant retrievals before generation, and does not enforce `ACL`/`tier`/`sensitivity`/`status` pre-filtering inside Qdrant queries.

## What Changes
- **Adaptive-RAG Complexity Router (`handler/agent/adaptive_router.py`)**: Classify queries into `direct`, `fast`, or `agentic` routes.
- **Zero-LLM CRAG Evaluator & Bounded Multi-Hop (`handler/agent/langgraph_rag.py`)**: Add `route` -> `retrieve` -> `crag_eval` -> (`refine_or_graph` up to `max_hops <= 4`) -> `generate` -> `postprocess` nodes to `LangGraphRAGAgent`.
- **On-Demand `search_graph` & ACL Pre-Filtering (`handler/tools/document_retriever.py`)**: Pass `user_context` (`acl_groups`, `max_tier`, `allowed_sensitivities`) into Qdrant `Filter` conditions during search, and expose `search_graph(query)` for multi-hop agentic queries.

## Impact
- Simple queries execute in `<= 2` LLM calls (`0` retrieval for `direct`, `1` for `fast`).
- Irrelevant retrievals are caught with `0` extra LLM calls via CRAG cross-encoder/score thresholding.
- Enterprise ACL/tier/sensitivity isolation is enforced at the vector DB query boundary.

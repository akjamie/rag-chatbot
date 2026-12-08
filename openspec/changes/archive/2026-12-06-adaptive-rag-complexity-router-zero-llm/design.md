# Design: Phase 3 Adaptive Agentic Routing (`adaptive-rag-complexity-router-zero-llm`)

## Architecture Overview
1. **Adaptive-RAG Router (`handler/agent/adaptive_router.py`)**:
   - `classify_query_route(query: str) -> Literal["direct", "fast", "agentic"]`:
     - `direct`: greetings, short conversational meta-queries.
     - `agentic`: multi-hop indicators (comparisons, "compare", "relationship", "how does X affect Y", multi-clause questions).
     - `fast`: standard single-hop factual/table lookups.
2. **Zero-LLM CRAG Evaluator (`evaluate_retrieval_crag`)**:
   - Computes top relevance score from retrieved `Document`s:
     - `>= high_threshold (0.7)` -> `correct` (proceed to `generate`)
     - `>= low_threshold (0.4)` -> `ambiguous` (if `hop < max_hops` and `route == "agentic"`, refine/graph; else `generate`)
     - `< low_threshold (0.4)` -> `incorrect` (if `hop < max_hops`, rewrite query or invoke `search_graph`; if exhausted and `strict_grounding`, return structured `refusal`).
3. **Bounded Multi-Hop Loop (`LangGraphRAGAgent`)**:
   - `RAGState` adds `route`, `hop_count`, `max_hops` (capped at `<= 4`), `crag_verdict`, and `user_context`.
   - Conditional edges loop `crag_eval -> refine -> retrieve` while `hop_count < max_hops` and `crag_verdict != "correct"`.
4. **ACL / Governance Pre-Filtering (`DocumentRetriever`)**:
   - `build_qdrant_acl_filter(user_context)` constructs Qdrant `Filter(must=[...])` for `metadata.status` (`INDEXED`), `metadata.acl_groups` (`MatchAny`), `metadata.tier`, and `metadata.sensitivity`.

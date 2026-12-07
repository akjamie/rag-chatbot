# Clarifications: adaptive-rag-complexity-router-zero-llm

> Requirement: "Add Adaptive-RAG complexity router, zero-LLM CRAG cross-encoder evaluator, bounded multi-hop loop, search_graph tool, and ACL pre-filtering"
> Mode: no-grill (self-settled)

## Requirement
"Add Adaptive-RAG complexity router, zero-LLM CRAG cross-encoder evaluator, bounded multi-hop loop, search_graph tool, and ACL pre-filtering"

## Settled decisions
1. **Adaptive-RAG Complexity Router (`route_query`)**: Route incoming queries into `direct` (greetings/simple chat, skip retrieval), `fast` (single-hop hybrid retrieval -> CRAG -> generate), or `agentic` (multi-hop bounded loop with `max_hops <= 4` and on-demand `search_graph` tool) using deterministic/lightweight heuristics + optional config overrides (`routing.mode`).
2. **Zero-LLM CRAG Evaluator**: Evaluate retrieved chunks using reranker/relevance scores (`correct >= 0.7`, `ambiguous >= 0.4`, `incorrect < 0.4`) without extra LLM calls, triggering query rewrite/re-retrieval (within `max_hops <= 4`) or structured refusal on `strict_grounding` when evidence remains `incorrect`.
3. **On-Demand `search_graph` Tool**: Remove Neo4j from the default single-hop `DocumentRetriever` path when `search.graph_on_demand_only` is true, and expose `search_graph` as an on-demand step inside the `agentic` multi-hop branch.
4. **ACL / Tier / Sensitivity / Status Pre-Filtering**: Build Qdrant `Filter` conditions (`acl_groups`, `tier`, `sensitivity`, `status == "INDEXED"`) inside `DocumentRetriever` before vector search (never post-filter).

## Open questions
<!-- (none) -->

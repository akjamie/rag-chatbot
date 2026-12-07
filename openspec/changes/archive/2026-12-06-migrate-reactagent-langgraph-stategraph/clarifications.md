# Clarifications: migrate-reactagent-langgraph-stategraph

> Requirement: "Migrate ReActAgent to LangGraph StateGraph with PostgresSaver, Qdrant dense+sparse RRF hybrid retrieval, Qwen3/bge-reranker-v2-m3 reranking, and Neo4j+Langfuse Docker Compose"
> Mode: no-grill (self-settled)

## Requirement
"Migrate ReActAgent to LangGraph StateGraph with PostgresSaver, Qdrant dense+sparse RRF hybrid retrieval, Qwen3/bge-reranker-v2-m3 reranking, and Neo4j+Langfuse Docker Compose"

## Settled decisions
1. **LangGraph StateGraph + Checkpointer**: Implement `LangGraphRAGAgent` in `handler/agent/langgraph_rag.py` using `langgraph.graph.StateGraph` (`retrieve` -> `generate` -> `postprocess`), `PostgresSaver` when configured/available with `InMemorySaver` fallback, and `astream_events(version="v2")`. Wire into `QueryHandler` via `features.use_langgraph` (default `True`), preserving `ReActAgent` fallback when `False`.
2. **Qdrant Native RRF Hybrid Retrieval**: Extend `DocumentRetriever` to support `search.hybrid_enabled` (default `False` until both repos toggle it on) using Qdrant `Prefetch(using="dense")` + `Prefetch(using="sparse")` + `FusionQuery(fusion=Fusion.RRF)` via `client.query_points`.
3. **Unified Reranker Adapter**: Add `RerankerAdapter` in `config/common_settings.py` / `handler/tools/reranker_adapter.py` supporting `bge` (`BAAI/bge-reranker-v2-m3`), `qwen3` (`Qwen/Qwen3-Reranker-0.6B`/`4B`), `jina` (`jinaai/jina-reranker-v3.5`), and `cross-encoder` with a uniform `compute_score(query, passages)` interface.
4. **Structured Citations & Refusal Contract**: `LangGraphRAGAgent` returns `citations[]`, `confidence`, `refusal` (structured object when Tier 1 / insufficient evidence), `suggested_questions`, `trace_summary`, and `usage`.
5. **Docker Compose**: Add `neo4j:5-community` and optional `langfuse` (`profiles: ["observability"]`) to `docker-compose.yml`.

## Open questions
<!-- (none) -->

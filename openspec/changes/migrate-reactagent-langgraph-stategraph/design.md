# Design: Phase 2 LangGraph & Hybrid Retrieval (`migrate-reactagent-langgraph-stategraph`)

## Architecture Overview
1. **LangGraph `StateGraph` (`handler/agent/langgraph_rag.py`)**:
   - `RAGState(TypedDict)`: `messages`, `query`, `user_id`, `session_id`, `request_id`, `documents`, `answer`, `citations`, `suggested_questions`, `confidence`, `refusal`, `trace_summary`, `usage`.
   - Nodes: `retrieve` (calls `DocumentRetriever` + `RAGTracer` span) -> `generate` (invokes `llm` with retrieved context + chat history) -> `postprocess` (extracts structured `citations[]`, evaluates `refusal` if insufficient evidence on strict/tier-1 queries, generates `suggested_questions` & `trace_summary`).
   - Checkpointer: `PostgresSaver` when `POSTGRES_URI` is set and `langgraph.checkpoint.postgres` is installed, otherwise `InMemorySaver`.
2. **Qdrant Native RRF (`handler/tools/document_retriever.py`)**:
   - When `search.hybrid_enabled` is `True` and `vectorstore` exposes `.client` & `.collection_name`, `BGEM3QueryEncoder` encodes the query into `dense` + `sparse` vectors, and `client.query_points` runs two `Prefetch` branches fused by `FusionQuery(fusion=Fusion.RRF)`.
3. **Reranker Adapter (`handler/tools/reranker_adapter.py`)**:
   - Wraps `FlagReranker` (`bge`), `CrossEncoder` (`cross-encoder` / `jina` / `qwen3`), or custom scorer into `.compute_score(query, passages) -> List[float]`.
4. **Docker Compose (`docker-compose.yml`)**:
   - Adds `neo4j:5-community` (ports `7474`, `7687`) and `langfuse` under `profiles: ["observability"]`.

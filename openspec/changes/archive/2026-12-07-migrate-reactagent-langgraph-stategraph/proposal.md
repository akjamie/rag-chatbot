# Proposal: Migrate to LangGraph StateGraph, Qdrant RRF Hybrid Retrieval, Modern Rerankers, and Unified Docker Stack

## Why
`ReActAgent` relies on legacy `langchain_classic` agent loops and simulated post-completion streaming, `DocumentRetriever` only queries unnamed dense vectors, `_get_rerank_model` is tied to legacy `ms-marco-MiniLM-L-12-v2`, and `docker-compose.yml` lacks Neo4j and Langfuse for full-stack local testing.

## What Changes
- **LangGraph `StateGraph` Agent (`handler/agent/langgraph_rag.py`, `handler/generic_query_handler.py`)**: Replace `ReActAgent` as the default domain query engine with `LangGraphRAGAgent` (`retrieve` -> `generate` -> `postprocess`), `PostgresSaver`/`InMemorySaver` checkpointing, `astream_events(v2)` streaming, and structured `citations[]` + `refusal` + `trace_summary` + `usage` output.
- **Qdrant Dense+Sparse RRF Retrieval (`handler/tools/document_retriever.py`)**: Add `search.hybrid_enabled` path executing Qdrant `Prefetch` (`dense` + `sparse`) + `FusionQuery(Fusion.RRF)` via `client.query_points`.
- **Modern Reranker Adapter (`handler/tools/reranker_adapter.py`, `config/common_settings.py`)**: Support `qwen3`, `jina`, `bge` (`BAAI/bge-reranker-v2-m3`), and `cross-encoder` behind a uniform `compute_score(query, passages)` interface.
- **Docker Compose (`docker-compose.yml`)**: Add `neo4j:5-community` and optional `langfuse` (`profiles: ["observability"]`).

## Impact
- Aligns `rag-chatbot` retrieval schema with `rag-chatbot-doc-preprocess` BGE-M3 named vectors.
- Enables true LangGraph checkpointing, `astream_events(v2)` streaming, and modern multilingual reranking.

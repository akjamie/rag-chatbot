# Clarifications: upgrade-offline-embedding-baai-bge-m3

- [SETTLED] Upgrade offline embedding model to `BAAI/bge-m3` (1024-dim multilingual) and reranker to `BAAI/bge-reranker-v2-m3` (`type: "bge"`, `normalize=True`).
- [SETTLED] Version Qdrant collections (`rag_docs_bge_m3`, `response_cache_bge_m3`) and use `QdrantVectorStore.from_existing_collection` on query startup to fail fast instead of silently querying stale `bge-large-en-v1.5` vectors or creating empty collections.
- [SETTLED] Re-calibrate `relevance_threshold` from `9.0` (legacy MiniLM raw logits) to `0.55` (`[0, 1]` normalized scale) and unwrap `RerankerAdapter.backend` in `DocumentRetriever` so `is_strong_reranker` applies `0.7` rerank weight.

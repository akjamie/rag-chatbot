# Design: upgrade-offline-embedding-baai-bge-m3

## Overview
- **Reranker Normalization & Weighting**: `FlagReranker(..., use_fp16=True, normalize=True)` produces `[0, 1]` probabilities matching Qdrant cosine `vector_score` (`[0, 1]`). `DocumentRetriever` unwraps `RerankerAdapter.backend` so `FlagReranker` receives `0.7` rerank weight (`0.3` vector weight), paired with `relevance_threshold: 0.55`.
- **Collection Versioning & Fail-Fast**: `rag_docs_bge_m3` and `response_cache_bge_m3` isolate the `bge-m3` vector space from legacy `rag_docs` (`bge-large-en-v1.5`). `CommonConfig.get_vector_store()` uses `QdrantVectorStore.from_existing_collection(...)` for retrieval so unindexed collections fail fast.

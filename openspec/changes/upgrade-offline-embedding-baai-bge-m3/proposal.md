# Proposal: upgrade-offline-embedding-baai-bge-m3

## Why
The default offline embedding (`BAAI/bge-large-en-v1.5`) and reranker (`cross-encoder/ms-marco-MiniLM-L-12-v2`) are English-only legacy models that rely on unnormalized raw logits (`relevance_threshold: 9.0`) and hardcoded local filesystem paths (`../models/models--cross-encoder--ms-marco-MiniLM-L12-v2`). Upgrading to multilingual `BAAI/bge-m3` and `BAAI/bge-reranker-v2-m3` with versioned Qdrant collections (`rag_docs_bge_m3`, `response_cache_bge_m3`) and `[0, 1]` score normalization improves bilingual EN/ZH retrieval while preventing silent cross-embedding vector corruption.

## What Changes
- Fix `UnboundLocalError` in `CommonConfig._get_rerank_model()` (`config/common_settings.py`) by importing `RerankerAdapter` at method top and pass `normalize=True` to `FlagReranker`.
- Unwrap `getattr(self.reranker, "backend", self.reranker)` in `DocumentRetriever.__init__()` (`handler/tools/document_retriever.py`) so `FlagReranker` / `bge` is recognized as a strong reranker (`0.7` rerank weight).
- Switch `CommonConfig.get_vector_store()` (`config/common_settings.py`) to `QdrantVectorStore.from_existing_collection(...)` for retrieval (`not isForCache`) so missing collections fail fast instead of creating silent empty collections.
- Update `CommonConfig.get_tokenizer()` and `cross-encoder` branch to use configured model names cleanly instead of legacy `../models/models--cross-encoder--ms-marco-MiniLM-L12-v2` paths.
- Update `config/app.yaml` (`embedding: BAAI/bge-m3`, `rerank: type=bge, model=BAAI/bge-reranker-v2-m3`, `collection_name: rag_docs_bge_m3`, `cache_collection_name: response_cache_bge_m3`, `relevance_threshold: 0.55`).
- Add regression tests in `tests/handler/test_reranker.py` and `tests/config/test_common_settings.py`.

## Capabilities
- `bge-m3-retrieval-upgrade`: Multilingual `BAAI/bge-m3` embedding, normalized `BAAI/bge-reranker-v2-m3` reranking, fail-fast versioned Qdrant collections, and calibrated `0.55` relevance threshold.

## Impact
- `config/common_settings.py`
- `config/app.yaml`
- `handler/tools/document_retriever.py`
- `tests/handler/test_reranker.py`
- `tests/config/test_common_settings.py`

## Out of Scope
- Changing online LLM/chatllm (`qwen3.8-flash`) or Laya System 1 router settings.

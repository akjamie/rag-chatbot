# Specification: bge-m3-retrieval-upgrade

## Purpose
Upgrade offline retrieval models to `BAAI/bge-m3` and normalized `BAAI/bge-reranker-v2-m3` with versioned, fail-fast Qdrant collections and calibrated `[0, 1]` relevance filtering.

## ADDED Requirements

### Requirement: BGE Reranker Initialization & Normalized Scoring
`CommonConfig._get_rerank_model()` MUST import `RerankerAdapter` before branching and initialize `FlagReranker` with `normalize=True`, and `DocumentRetriever` MUST unwrap `RerankerAdapter.backend` when determining `is_strong_reranker`.

#### Scenario: CommonConfig loads BGE reranker and DocumentRetriever preserves relevant documents
- **GIVEN** `app.models.rerank` has `type: "bge"` and `model: "BAAI/bge-reranker-v2-m3"` and `relevance_threshold: 0.55`
- **WHEN** `CommonConfig.get_model("rerank")` and `DocumentRetriever._model_rerank` run
- **THEN** `RerankerAdapter(FlagReranker(..., normalize=True))` is returned without `UnboundLocalError`, `rerank_weight` is `0.7`, and relevant documents pass `relevance_threshold: 0.55`

**Acceptance criteria**
- [ ] AC1: `CommonConfig.get_model("rerank")` with `type: "bge"` returns `RerankerAdapter` wrapping `FlagReranker(..., use_fp16=True, normalize=True)` (test: tests/handler/test_reranker.py)
- [ ] AC2: `DocumentRetriever` unwraps `RerankerAdapter.backend` so `rerank_weight == 0.7` and relevant documents survive `relevance_threshold == 0.55` (test: tests/handler/test_reranker.py)

### Requirement: Fail-Fast Versioned Qdrant Collection
`CommonConfig.get_vector_store()` MUST use `QdrantVectorStore.from_existing_collection(...)` for retrieval (`isForCache=False`) against `rag_docs_bge_m3`.

#### Scenario: Retrieval fails fast if versioned Qdrant collection does not exist
- **GIVEN** `app.embedding.vector_store.collection_name` is `"rag_docs_bge_m3"`
- **WHEN** `CommonConfig.get_vector_store(isForCache=False)` is called
- **THEN** it calls `QdrantVectorStore.from_existing_collection` with `collection_name="rag_docs_bge_m3"` instead of creating an empty collection

**Acceptance criteria**
- [ ] AC3: `CommonConfig.get_vector_store(isForCache=False)` calls `QdrantVectorStore.from_existing_collection` with `collection_name="rag_docs_bge_m3"` (test: tests/config/test_common_settings.py)

## Constraints & NFRs
- Compatible with existing `rag-chatbot/venv` (`FlagEmbedding==1.4.2`, `transformers==5.26.0`, `langchain-huggingface==1.3.0`).

## Out of Scope
- Online LLM (`qwen3.8-flash`) or Laya router changes.

## Test Strategy
- Unit tests in `tests/handler/test_reranker.py` and `tests/config/test_common_settings.py`, plus full `pytest tests -v`.

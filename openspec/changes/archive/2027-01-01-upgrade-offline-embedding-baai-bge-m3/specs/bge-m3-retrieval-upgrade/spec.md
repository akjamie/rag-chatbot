# Specification: bge-m3-retrieval-upgrade

## Purpose
Upgrade offline retrieval models to `BAAI/bge-m3` and normalized `BAAI/bge-reranker-v2-m3` behind the stable `rag_docs` Qdrant alias with named `"dense"` vector detection and calibrated `[0, 1]` relevance filtering.

## ADDED Requirements

### Requirement: BGE Reranker Initialization & Normalized Scoring
`CommonConfig._get_rerank_model()` MUST import `RerankerAdapter` before branching and initialize `FlagReranker` with `normalize=True` (and `Sigmoid` for `cross-encoder`/`jina`), and `DocumentRetriever` MUST unwrap `RerankerAdapter.backend` (checking module/qualname/config) when determining `is_strong_reranker`.

#### Scenario: CommonConfig loads BGE reranker and DocumentRetriever preserves relevant documents
- **GIVEN** `app.models.rerank` has `type: "bge"` and `model: "BAAI/bge-reranker-v2-m3"` and `relevance_threshold: 0.55`
- **WHEN** `CommonConfig.get_model("rerank")` and `DocumentRetriever._model_rerank` run
- **THEN** `RerankerAdapter(FlagReranker(..., normalize=True))` is returned without `UnboundLocalError`, `rerank_weight` is `0.7`, and relevant documents pass `relevance_threshold: 0.55`

**Acceptance criteria**
- [ ] AC1: `CommonConfig.get_model("rerank")` with `type: "bge"` returns `RerankerAdapter` wrapping `FlagReranker(..., use_fp16=True, normalize=True)` and `cross-encoder` uses `Sigmoid` (test: tests/handler/test_reranker.py)
- [ ] AC2: `DocumentRetriever` recognizes real `FlagReranker` (`BaseReranker`) wrapped in `RerankerAdapter` so `rerank_weight == 0.7` and relevant documents survive `relevance_threshold == 0.55` (test: tests/handler/test_reranker.py)

### Requirement: Fail-Fast Qdrant Alias & Named-Vector Connection
`CommonConfig.get_vector_store()` MUST use `QdrantVectorStore.from_existing_collection(...)` for retrieval (`isForCache=False`) against the stable `rag_docs` alias with `vector_name="dense"` when named vectors exist, and safely handle `isForCache=True` without `KeyError`.

#### Scenario: Retrieval connects via rag_docs alias and detects named dense vector
- **GIVEN** `app.embedding.vector_store.collection_name` is `"rag_docs"` and Qdrant collection config defines `{"dense": ...}`
- **WHEN** `CommonConfig.get_vector_store(isForCache=False)` is called
- **THEN** it calls `QdrantVectorStore.from_existing_collection` with `collection_name="rag_docs"` and `vector_name="dense"`

**Acceptance criteria**
- [ ] AC3: `CommonConfig.get_vector_store(isForCache=False)` calls `QdrantVectorStore.from_existing_collection` with `collection_name="rag_docs"` and `vector_name="dense"` for hybrid collections, and `isForCache=True` does not raise `KeyError` when `app.query_agent.cache` is omitted (test: tests/config/test_common_settings.py)

## Constraints & NFRs
- Compatible with existing `rag-chatbot/venv` (`FlagEmbedding==1.4.2`, `transformers==5.26.0`, `langchain-huggingface==1.3.0`).

## Out of Scope
- Online LLM (`qwen3.8-flash`) or Laya router changes.

## Test Strategy
- Unit tests in `tests/handler/test_reranker.py` and `tests/config/test_common_settings.py`, plus full `pytest tests -v`.

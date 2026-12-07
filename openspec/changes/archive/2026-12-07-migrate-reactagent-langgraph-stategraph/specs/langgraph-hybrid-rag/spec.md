# Delta Spec: LangGraph StateGraph & Hybrid RRF Retrieval

## Purpose
Migrate domain query execution from `ReActAgent` to LangGraph `StateGraph` with `PostgresSaver`/`InMemorySaver` checkpointing, Qdrant dense+sparse RRF hybrid retrieval, and modern reranker support (`Qwen3-Reranker`, `jina-reranker-v3.5`, `bge-reranker-v2-m3`).

## ADDED Requirements

### Requirement: LangGraph StateGraph Execution and Structured Contract
`LangGraphRAGAgent` SHALL execute `retrieve -> generate -> postprocess` as a compiled LangGraph `StateGraph` with checkpointer support and return structured `answer`, `citations`, `confidence`, `refusal`, `suggested_questions`, `trace_summary`, and `usage`.

#### Scenario: Domain query executes via LangGraph StateGraph
- **GIVEN** a configured `LangGraphRAGAgent` with mocked LLM and `DocumentRetriever`
- **WHEN** `process_query` is called with a user query and `session_id`
- **THEN** it executes `retrieve -> generate -> postprocess`, persists thread state in the checkpointer, and returns structured `citations` and `trace_summary`

#### Scenario: Insufficient evidence triggers structured refusal
- **GIVEN** a Tier-1 / strict query where `DocumentRetriever` returns no documents
- **WHEN** `LangGraphRAGAgent.process_query` executes
- **THEN** `refusal` is populated with a structured reason and `confidence` is below threshold

**Acceptance criteria**
- [ ] AC1: `LangGraphRAGAgent` compiles a `StateGraph` with `retrieve`, `generate`, `postprocess` nodes and checkpointer, returning structured `citations` and `trace_summary` (test: tests/handler/test_langgraph_hybrid_rag.py)
- [ ] AC2: `LangGraphRAGAgent` returns a structured `refusal` and low `confidence` when evidence is insufficient for strict/Tier-1 queries (test: tests/handler/test_langgraph_hybrid_rag.py)

### Requirement: Qdrant Named Dense+Sparse Native RRF Retrieval
`DocumentRetriever` SHALL support Qdrant `Prefetch` (`dense` + `sparse`) with `FusionQuery(Fusion.RRF)` via `client.query_points` when `search.hybrid_enabled` is true.

#### Scenario: Hybrid search executes Qdrant RRF query_points
- **GIVEN** `DocumentRetriever` with `search.hybrid_enabled=True` and a mocked Qdrant client + query encoder
- **WHEN** `DocumentRetriever.run(query="table extraction")` is called
- **THEN** `client.query_points` is invoked with `dense` and `sparse` `Prefetch` branches and `Fusion.RRF`, returning `Document` objects with `vector_score`

**Acceptance criteria**
- [ ] AC2: `DocumentRetriever` performs Qdrant `Prefetch` + `Fusion.RRF` hybrid search when `hybrid_enabled` is enabled (test: tests/handler/test_langgraph_hybrid_rag.py)

### Requirement: Pluggable Modern Reranker Adapter
`RerankerAdapter` and `CommonConfig._get_rerank_model` SHALL support `qwen3`, `jina`, `bge` (`bge-reranker-v2-m3`), and `cross-encoder` behind a uniform `compute_score(query, passages)` interface.

#### Scenario: RerankerAdapter normalizes scores across backends
- **GIVEN** a `CrossEncoder`-style `.predict(pairs)` model or a `FlagReranker`-style `.compute_score(pairs)` model
- **WHEN** `RerankerAdapter.compute_score(query, passages)` is called
- **THEN** it returns a list of float scores matching `len(passages)`

**Acceptance criteria**
- [ ] AC3: `RerankerAdapter` normalizes `compute_score` across `qwen3`, `jina`, `bge`, and `cross-encoder` models (test: tests/handler/test_langgraph_hybrid_rag.py)

## Test Strategy
Unit tests in `tests/handler/test_langgraph_hybrid_rag.py` will verify:
1. `LangGraphRAGAgent` end-to-end graph execution, checkpointing, `astream_events(v2)`, and structured `refusal` when no evidence is found.
2. `DocumentRetriever` Qdrant `Prefetch` + `Fusion.RRF` hybrid search path.
3. `RerankerAdapter` score normalization for `CrossEncoder` and `FlagReranker` backends.
4. `QueryHandler` routing to `LangGraphRAGAgent` when `features.use_langgraph` is enabled.

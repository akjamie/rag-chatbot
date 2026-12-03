# Spec: lightrag-multihop-graph-benchmark

## Purpose
Provide a LightRAG dual-level (local entity + global theme) graph retrieval pilot integrated into `DocumentRetriever.search_graph` with fail-closed governance/ACL filtering, and a reproducible multi-hop golden-set benchmark comparing `graph_hybrid` against `vector_only` retrieval.

## ADDED Requirements

### Requirement: Dual-Level LightRAG Pilot Retrieval
The system SHALL provide a `LightRAGPilot` retriever supporting `local` (entity-neighborhood), `global` (theme/community), and `dual` (RRF `k=60` fused local + global) retrieval modes over indexed documents, with deterministic entity/co-occurrence extraction when `relations=None` and unconditional fail-closed `status` and `acl_groups` filtering.

#### Scenario: Local mode retrieves direct entity neighborhood
- **GIVEN** an indexed corpus with entity-linked documents
- **WHEN** `LightRAGPilot.retrieve(query, mode="local", top_k=5)` is called
- **THEN** matching entity-neighborhood documents SHALL be returned with `metadata["retrieval_level"] == "local"` and `metadata["relevance_score"]`.

#### Scenario: Global mode retrieves theme-level matches
- **GIVEN** an indexed corpus with `metadata["themes"]` or thematic keyword overlap
- **WHEN** `LightRAGPilot.retrieve(query, mode="global", top_k=5)` is called
- **THEN** matching theme-level documents SHALL be returned with `metadata["retrieval_level"] == "global"` and `metadata["relevance_score"]`.

#### Scenario: Dual mode surfaces multi-hop bridge documents
- **GIVEN** a corpus where Query A mentions Entity X, Document 1 links Entity X to Bridge Entity Y, and Document 2 describes Bridge Entity Y's policy
- **WHEN** `LightRAGPilot.retrieve(query, mode="dual", top_k=5)` is called
- **THEN** both Document 1 and Document 2 SHALL be returned in the top-k results with `metadata["retrieval_level"] == "dual"`.

#### Scenario: Fail-closed ACL and governance status filtering
- **GIVEN** a corpus containing `INDEXED` (`acl_groups=["eng"]`, `["public"]`, `["hr"]`), `QUARANTINED`, missing-`status`, and missing-`acl_groups` documents
- **WHEN** `LightRAGPilot.retrieve(query, user_context={"acl_groups": ["eng"]})` is called (and when `user_context=None` or `{}`)
- **THEN** documents missing `status`, non-`INDEXED` documents, and documents missing `acl_groups` SHALL be excluded; `user_context={"acl_groups": ["eng"]}` admits only `["eng"]` and `["public"]`, while `user_context=None/{}` admits only `["public"]`.

**Acceptance criteria**
- [ ] AC1: `LightRAGPilot.retrieve(..., mode="local")` returns entity-neighborhood documents with `retrieval_level == "local"` and deterministic `relations=None` extraction (test: tests/test_lightrag_multihop_benchmark.py)
- [ ] AC2: `LightRAGPilot.retrieve(..., mode="global")` returns theme-level documents with `retrieval_level == "global"` (test: tests/test_lightrag_multihop_benchmark.py)
- [ ] AC3: `LightRAGPilot.retrieve(..., mode="dual")` fuses local + global via RRF (`k=60`) and surfaces 2-hop bridge documents (test: tests/test_lightrag_multihop_benchmark.py)
- [ ] AC4: `LightRAGPilot.retrieve` unconditionally requires `status == "INDEXED"` and fail-closed `acl_groups` (`missing` denied, `None/{}` -> `"public"` only) (test: tests/test_lightrag_multihop_benchmark.py)

### Requirement: DocumentRetriever.search_graph LightRAG Integration
`DocumentRetriever.search_graph` SHALL accept optional `mode: str = "legacy"` and `user_context: Optional[Dict[str, Any]] = None` parameters, preserving identical `graph_store_helper` behavior for `mode="legacy"`, fusing `self.graph_store_helper` and `self.lightrag_pilot` via RRF (`k=60`, dedup by `doc_id|source|sha256`) when `mode in {"dual", "local", "global"}`, and falling back gracefully when either component is `None`.

#### Scenario: Legacy default preserves existing caller behavior
- **GIVEN** a `DocumentRetriever` instance with `graph_store_helper` configured
- **WHEN** `retriever.search_graph("query", max_documents=5)` is called without `mode`
- **THEN** it SHALL return the exact `graph_store_helper.find_related_chunks` output without invoking `lightrag_pilot`.

#### Scenario: Dual mode fuses reused helper and LightRAGPilot with fallback
- **GIVEN** a `DocumentRetriever` with `lightrag_pilot` configured (and `graph_store_helper` present or `None`)
- **WHEN** `retriever.search_graph("query", max_documents=5, mode="dual", user_context={"acl_groups": ["eng"]})` is called
- **THEN** it SHALL return deduplicated RRF-fused results (or fall back to `graph_store_helper` if `lightrag_pilot` is `None`, or `[]` if both are `None`).

**Acceptance criteria**
- [ ] AC5: `DocumentRetriever.search_graph(query, max_documents=5)` defaults to `mode="legacy"` and preserves exact `graph_store_helper` output equivalence (test: tests/test_lightrag_multihop_benchmark.py)
- [ ] AC6: `DocumentRetriever.search_graph(..., mode="dual")` fuses `graph_store_helper` + `lightrag_pilot` with dedup and falls back cleanly when either is `None` (test: tests/test_lightrag_multihop_benchmark.py)

### Requirement: Multi-Hop Golden-Set Graph vs Vector Benchmark
The evaluation suite SHALL include `eval/multihop_golden_set.json` (using the `eval/golden_set.json` query schema plus a committed offline `corpus` and `relations` fixture) and `eval/graph_vs_vector_benchmark.py` (`k=60`, equal weights `1.0`) reporting `Recall@k` and `MRR` for both `vector_only` and `graph_hybrid`.

#### Scenario: Benchmark reports reproducible metrics and graph_hybrid wins on committed multi-hop fixture
- **GIVEN** the committed fixture `eval/multihop_golden_set.json` with multi-hop entity-bridging queries
- **WHEN** `run_graph_vs_vector_benchmark()` executes with `top_k=5`
- **THEN** it SHALL return `vector_only` and `graph_hybrid` (`recall_at_k`, `mrr`) metrics, and on the committed multi-hop fixture `graph_hybrid["recall_at_k"] > vector_only["recall_at_k"]` and `graph_hybrid["mrr"] > vector_only["mrr"]`.

**Acceptance criteria**
- [ ] AC7: `run_graph_vs_vector_benchmark()` computes deterministic `Recall@k` and `MRR` for `vector_only` and `graph_hybrid` (`k=60`) using the `eval/golden_set.json`-aligned schema (test: tests/test_lightrag_multihop_benchmark.py)
- [ ] AC8: On the committed multi-hop fixture `eval/multihop_golden_set.json`, `graph_hybrid` strictly beats `vector_only` in `Recall@k` and `MRR` (test: tests/test_lightrag_multihop_benchmark.py)

## Test Strategy
- Deterministic offline unit and benchmark tests in `tests/test_lightrag_multihop_benchmark.py` without live Neo4j, Qdrant, or LLM endpoints.
- Covers `local`/`global`/`dual` modes, `relations=None` extraction, unconditional `status == "INDEXED"` + fail-closed `acl_groups`, `DocumentRetriever.search_graph` legacy equivalence + dual fusion/fallback, and `run_graph_vs_vector_benchmark()` regression assertion.

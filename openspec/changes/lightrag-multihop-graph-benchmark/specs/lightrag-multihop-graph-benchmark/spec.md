# Spec: lightrag-multihop-graph-benchmark

## Purpose
Provide a LightRAG dual-level (local entity + global theme) graph retrieval pilot wired into `DocumentRetriever.search_graph` with unconditional fail-closed governance/ACL filtering across all fused sources, and a reproducible multi-hop golden-set regression benchmark (`top_k=5`, `k_rrf=60`) comparing `graph_hybrid` against `vector_only`.

## ADDED Requirements

### Requirement: Dual-Level LightRAG Pilot Retrieval
The system SHALL provide a `LightRAGPilot` retriever (with `from_documents` factory and `index_documents`) supporting `local` (entity-neighborhood), `global` (theme/community), and `dual` (RRF `k_rrf=60` fused local + global) retrieval modes, deterministic entity/co-occurrence extraction when `relations=None`, and unconditional fail-closed `status == "INDEXED"` and `acl_groups` filtering.

#### Scenario: Local mode retrieves direct entity neighborhood
- **GIVEN** an indexed corpus with entity-linked documents (or `relations=None` deterministic extraction)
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
- [ ] AC3: `LightRAGPilot.retrieve(..., mode="dual")` fuses local + global via RRF (`k_rrf=60`) and surfaces 2-hop bridge documents (test: tests/test_lightrag_multihop_benchmark.py)
- [ ] AC4: `LightRAGPilot.retrieve` unconditionally requires `status == "INDEXED"` and fail-closed `acl_groups` (`missing` denied, `None/{}` -> `"public"` only) (test: tests/test_lightrag_multihop_benchmark.py)

### Requirement: DocumentRetriever.search_graph LightRAG Integration
`DocumentRetriever.__init__` SHALL accept optional `lightrag_pilot: Optional[LightRAGPilot] = None`, and `DocumentRetriever.search_graph` SHALL accept optional `mode: str = "legacy"` and `user_context: Optional[Dict[str, Any]] = None`, preserving `mode="legacy"` behavior (including `relevance_score` defaulting and exception-swallowing to `[]`), fusing `self.graph_store_helper` + `self.lightrag_pilot` via RRF (`k_rrf=60`, dedup by `doc_id|source|sha256`) in `mode in {"dual", "local", "global"}` with unconditional fail-closed `status == "INDEXED"` + `acl_groups` filtering across ALL fused results (including helper-derived docs), and falling back cleanly when either component is `None`.

#### Scenario: Legacy default preserves existing caller behavior
- **GIVEN** a `DocumentRetriever` instance with `graph_store_helper` configured
- **WHEN** `retriever.search_graph("query", max_documents=5)` is called without `mode`
- **THEN** it SHALL return the exact `graph_store_helper.find_related_chunks` output (with `relevance_score` defaulting and exception-swallowing to `[]`) without invoking `lightrag_pilot`.

#### Scenario: Dual mode wires pilot, enforces fail-closed filtering on fused helper + pilot docs, and falls back when None
- **GIVEN** a `DocumentRetriever` constructed with `lightrag_pilot` and/or `graph_store_helper` returning `QUARANTINED` or unauthorized `acl_groups` documents
- **WHEN** `retriever.search_graph("query", max_documents=5, mode="dual", user_context={"acl_groups": ["eng"]})` is called (and when `lightrag_pilot=None` or both are `None`)
- **THEN** fused results from BOTH `graph_store_helper` and `lightrag_pilot` SHALL be deduplicated, filtered by unconditional `status == "INDEXED"` + fail-closed `acl_groups`, fall back to filtered `graph_store_helper` when `lightrag_pilot is None`, and return `[]` when both are `None`.

**Acceptance criteria**
- [ ] AC5: `DocumentRetriever.search_graph(query, max_documents=5)` defaults to `mode="legacy"` and preserves exact `graph_store_helper` wrapper equivalence (`relevance_score` defaulting + exception swallowing) (test: tests/test_lightrag_multihop_benchmark.py)
- [ ] AC6: `DocumentRetriever(..., lightrag_pilot=pilot)` wires the pilot into `search_graph(..., mode="dual")` and enforces unconditional `status == "INDEXED"` + fail-closed `acl_groups` across BOTH `graph_store_helper` and `lightrag_pilot` fused outputs (test: tests/test_lightrag_multihop_benchmark.py)
- [ ] AC7: `DocumentRetriever.search_graph(..., mode="dual")` falls back to `graph_store_helper` when `lightrag_pilot is None` and returns `[]` when both are `None` (test: tests/test_lightrag_multihop_benchmark.py)

### Requirement: Multi-Hop Golden-Set Graph vs Vector Benchmark
The evaluation suite SHALL include `eval/multihop_golden_set.json` (with `queries` aligned to `eval/golden_set.json` plus a committed offline `corpus` and `relations` fixture, consumed solely by the new benchmark) and `eval/graph_vs_vector_benchmark.py` (`top_k=5`, `k_rrf=60`, equal weights `1.0`) reporting `Recall@top_k` and `MRR` for `vector_only` and `graph_hybrid`.

#### Scenario: Benchmark reports reproducible metrics and passes regression guard on committed multi-hop fixture
- **GIVEN** the committed fixture `eval/multihop_golden_set.json` with multi-hop entity-bridging queries
- **WHEN** `run_graph_vs_vector_benchmark(top_k=5, k_rrf=60)` executes
- **THEN** it SHALL return `vector_only` and `graph_hybrid` (`recall_at_k`, `mrr`, `top_k`, `k_rrf`) metrics, and as a regression guard on the committed fixture `graph_hybrid["recall_at_k"] > vector_only["recall_at_k"]` and `graph_hybrid["mrr"] > vector_only["mrr"]`.

**Acceptance criteria**
- [ ] AC8: `run_graph_vs_vector_benchmark(top_k=5, k_rrf=60)` computes deterministic `Recall@top_k` and `MRR` for `vector_only` and `graph_hybrid` using the `eval/golden_set.json`-aligned query schema (test: tests/test_lightrag_multihop_benchmark.py)
- [ ] AC9: As a deterministic regression guard on the committed multi-hop fixture `eval/multihop_golden_set.json`, `graph_hybrid` beats `vector_only` in `Recall@top_k` (`top_k=5`) and `MRR` (test: tests/test_lightrag_multihop_benchmark.py)

## Test Strategy
- Deterministic offline unit and benchmark tests in `tests/test_lightrag_multihop_benchmark.py` without live Neo4j, Qdrant, or LLM endpoints.
- Covers `local`/`global`/`dual` modes, `relations=None` extraction, unconditional `status == "INDEXED"` + fail-closed `acl_groups` across both `LightRAGPilot` and fused `graph_store_helper` results, `DocumentRetriever` constructor wiring, legacy equivalence + `None` fallbacks, and `run_graph_vs_vector_benchmark(top_k=5, k_rrf=60)` regression guard.

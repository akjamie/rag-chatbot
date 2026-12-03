# Spec: lightrag-multihop-graph-benchmark

## Purpose
Provide a LightRAG dual-level (local entity + global theme) graph retrieval pilot integrated into `DocumentRetriever.search_graph` and a reproducible multi-hop golden-set benchmark proving GraphRAG beats vector-only retrieval.

## ADDED Requirements

### Requirement: Dual-Level LightRAG Pilot Retrieval
The system SHALL provide a `LightRAGPilot` retriever supporting `local` (entity-neighborhood), `global` (theme/community), and `dual` (RRF-fused local + global) retrieval modes over indexed documents and entity-relation edges.

#### Scenario: Dual-level retrieval surfaces multi-hop bridge documents
- **GIVEN** a corpus where Query A mentions Entity X, Document 1 links Entity X to Bridge Entity Y, and Document 2 describes Bridge Entity Y's policy
- **WHEN** `LightRAGPilot.retrieve(query, mode="dual", top_k=5)` is called
- **THEN** both Document 1 and Document 2 SHALL be returned in the top-k results with `metadata["retrieval_level"]` and `metadata["relevance_score"]` populated.

#### Scenario: Fail-closed ACL and governance status filtering
- **GIVEN** a corpus containing `QUARANTINED` documents and documents restricted to `acl_groups=["hr"]`
- **WHEN** `LightRAGPilot.retrieve(query, user_context={"acl_groups": ["eng"]})` is called
- **THEN** only documents with `status == "INDEXED"` (when status is present) and matching `acl_groups` SHALL be returned.

**Acceptance criteria**
- [ ] AC1: `LightRAGPilot` supports `local`, `global`, and `dual` modes and surfaces multi-hop bridge documents (test: tests/test_lightrag_multihop_benchmark.py)
- [ ] AC2: `LightRAGPilot` enforces fail-closed `status == "INDEXED"` and `acl_groups` filtering (test: tests/test_lightrag_multihop_benchmark.py)

### Requirement: DocumentRetriever.search_graph LightRAG Integration
`DocumentRetriever.search_graph` SHALL accept optional `mode: str = "dual"` and `user_context: Optional[Dict[str, Any]] = None` parameters, fusing `graph_store_helper` and `lightrag_pilot` results while preserving backward compatibility for existing callers.

#### Scenario: Backward-compatible call without mode or user_context
- **GIVEN** a `DocumentRetriever` instance with `graph_store_helper` and/or `lightrag_pilot` configured
- **WHEN** `retriever.search_graph("query", max_documents=5)` is called without optional parameters
- **THEN** it SHALL return deduplicated `Document` results without raising `TypeError`.

**Acceptance criteria**
- [ ] AC3: `DocumentRetriever.search_graph` integrates `LightRAGPilot` alongside `graph_store_helper` with deduplication and full backward compatibility (test: tests/test_lightrag_multihop_benchmark.py)

### Requirement: Multi-Hop Golden-Set Graph vs Vector Benchmark
The evaluation suite SHALL include `eval/multihop_golden_set.json` and `eval/graph_vs_vector_benchmark.py` to compare `vector_only` against `graph_hybrid` (`vector + search_graph` RRF) on `Recall@k` and `MRR`.

#### Scenario: Graph hybrid beats vector-only on multi-hop golden set
- **GIVEN** `eval/multihop_golden_set.json` with multi-hop entity-bridging queries
- **WHEN** `run_graph_vs_vector_benchmark()` executes against the multi-hop golden set
- **THEN** `graph_hybrid["recall_at_k"]` SHALL be strictly greater than `vector_only["recall_at_k"]` and `graph_hybrid["mrr"]` SHALL be strictly greater than `vector_only["mrr"]`.

**Acceptance criteria**
- [ ] AC4: `run_graph_vs_vector_benchmark()` demonstrates `graph_hybrid` strictly outperforming `vector_only` in both `Recall@k` and `MRR` on `eval/multihop_golden_set.json` (test: tests/test_lightrag_multihop_benchmark.py)

## Test Strategy
- Unit and integration tests in `tests/test_lightrag_multihop_benchmark.py` running deterministically offline without live Neo4j, Qdrant, or LLM calls.
- Verify `LightRAGPilot` (`local`/`global`/`dual`), fail-closed `status`/`acl_groups` filtering, `DocumentRetriever.search_graph` backward compatibility, and `run_graph_vs_vector_benchmark()` passing `graph_hybrid > vector_only`.

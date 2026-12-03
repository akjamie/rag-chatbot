# Clarifications: lightrag-multihop-graph-benchmark

> Requirement: "Phase 4: LightRAG dual-level retrieval pilot and multi-hop golden-set benchmark proving GraphRAG beats vector-only"
> Mode: no-grill (self-settled)

## Requirement
"Phase 4: LightRAG dual-level retrieval pilot and multi-hop golden-set benchmark proving GraphRAG beats vector-only"

## Settled decisions
1. **Dual-Level Graph Retrieval (`LightRAGPilot`)**: Implement `handler/tools/lightrag_pilot.py` providing dual-level retrieval (`local` entity-neighborhood traversal + `global` high-level theme/community key-value matching) backed by an in-memory graph index (or Neo4j `GraphStoreHelper` when available) with zero mandatory external API calls.
2. **Backward-Compatible `DocumentRetriever.search_graph` Integration**: Extend `DocumentRetriever.search_graph(query, max_documents=5, mode="dual", user_context=None)` to fuse Neo4j `graph_store_helper` results with `LightRAGPilot` results when configured, deduplicating by `doc_id` / content hash and enforcing `metadata.status == "INDEXED"` and ACL `acl_groups` fail-closed filtering when `user_context` is supplied.
3. **Multi-Hop Golden Set & Benchmark Runner**: Add `eval/multihop_golden_set.json` (containing multi-hop entity-bridging queries across interconnected documents) and `eval/graph_vs_vector_benchmark.py` computing `Recall@k` and `MRR` for `vector_only` vs `graph_hybrid` (`vector + search_graph` RRF), asserting that `graph_hybrid` strictly outperforms `vector_only` on multi-hop queries.
4. **Offline Deterministic Testability**: All unit and benchmark tests run deterministically offline without requiring live Neo4j, Qdrant, or LLM endpoints.

## Open questions
(none)

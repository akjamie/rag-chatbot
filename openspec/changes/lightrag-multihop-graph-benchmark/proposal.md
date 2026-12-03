# Proposal: lightrag-multihop-graph-benchmark

## Why
Phase 4 of `rag_architecture_design.md` requires a LightRAG pilot and empirical proof that GraphRAG (`search_graph`) outperforms vector-only retrieval on multi-hop golden-set queries. Currently, `DocumentRetriever.search_graph` delegates solely to `GraphStoreHelper.find_related_chunks` without dual-level (local entity + global theme) indexing or a dedicated multi-hop vector-vs-graph benchmark.

## What Changes
- **LightRAG Dual-Level Pilot (`handler/tools/lightrag_pilot.py`)**: Lightweight dual-level (local entity + global theme) graph retriever with deterministic entity/relation extraction, RRF fusion, and ACL/status metadata filtering.
- **`DocumentRetriever.search_graph` Enhancement (`handler/tools/document_retriever.py`)**: Optional `mode` (`"dual" | "local" | "global"`) and `lightrag_pilot` integration, preserving existing `search_graph(query, max_documents=5)` callers.
- **Multi-Hop Golden-Set Benchmark (`eval/multihop_golden_set.json`, `eval/graph_vs_vector_benchmark.py`)**: Reproducible benchmark comparing `vector_only` vs `graph_hybrid` (`Recall@k`, `MRR`, latency) on multi-hop entity-bridging queries.
- **Unit & Acceptance Tests (`tests/test_lightrag_multihop_benchmark.py`)**: Deterministic tests covering dual-level retrieval, ACL fail-closed filtering, and `graph_hybrid > vector_only` on multi-hop recall/MRR.

## Impact
- Affected components: `handler/tools/lightrag_pilot.py`, `handler/tools/document_retriever.py`, `eval/multihop_golden_set.json`, `eval/graph_vs_vector_benchmark.py`, `tests/test_lightrag_multihop_benchmark.py`.
- Backward compatibility: Existing `search_graph(query, max_documents)` signature and `six_layer_eval.py` remain fully compatible.

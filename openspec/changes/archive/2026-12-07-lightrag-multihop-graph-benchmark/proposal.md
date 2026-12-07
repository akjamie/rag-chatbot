# Proposal: lightrag-multihop-graph-benchmark

## Why
Phase 4 of `rag_architecture_design.md` calls for a LightRAG dual-level retrieval pilot (`local` entity + `global` theme) and a deterministic multi-hop golden-set benchmark comparing `graph_hybrid` (`vector + search_graph` RRF) against `vector_only` retrieval as a regression guard. Currently, `DocumentRetriever.search_graph` delegates solely to `GraphStoreHelper.find_related_chunks` without dual-level indexing, fail-closed status/ACL filtering on graph results, or a dedicated multi-hop benchmark.

## What Changes
- **LightRAG Dual-Level Pilot (`handler/tools/lightrag_pilot.py`)**: Lightweight dual-level (local entity + global theme) graph retriever with deterministic entity/co-occurrence extraction (`relations=None`), RRF fusion (`k_rrf=60`), and unconditional fail-closed `status == "INDEXED"` + `acl_groups` filtering.
- **`DocumentRetriever.search_graph` Enhancement (`handler/tools/document_retriever.py`)**: Constructor wiring `lightrag_pilot: Optional[LightRAGPilot] = None` and optional `mode` (`"legacy" | "dual" | "local" | "global"`) + `user_context` parameters, preserving exact legacy behavior when `mode="legacy"` and enforcing fail-closed status/ACL filtering across the entire fused output when `mode in {"dual", "local", "global"}`.
- **Multi-Hop Golden-Set Benchmark (`eval/multihop_golden_set.json`, `eval/graph_vs_vector_benchmark.py`)**: Committed offline multi-hop fixture and reproducible benchmark comparing `vector_only` vs `graph_hybrid` (`Recall@top_k`, `MRR`, `top_k=5`, `k_rrf=60`).
- **Unit & Acceptance Tests (`tests/test_lightrag_multihop_benchmark.py`)**: Deterministic tests covering dual-level retrieval, fused ACL/status fail-closed filtering, constructor wiring, and the `graph_hybrid > vector_only` multi-hop regression guard.

## Impact
- Affected components: `handler/tools/lightrag_pilot.py`, `handler/tools/document_retriever.py`, `eval/multihop_golden_set.json`, `eval/graph_vs_vector_benchmark.py`, `tests/test_lightrag_multihop_benchmark.py`.
- Backward compatibility: Existing `search_graph(query, max_documents)` callers default to `mode="legacy"` with identical output; `SixLayerEvaluator.evaluate_all` and `eval/golden_set.json` remain unchanged.

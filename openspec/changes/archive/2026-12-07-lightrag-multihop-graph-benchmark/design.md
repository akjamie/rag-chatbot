# Technical Design: lightrag-multihop-graph-benchmark

> Requirement: "Phase 4: LightRAG dual-level retrieval pilot and multi-hop golden-set benchmark proving GraphRAG beats vector-only"

## 1. Context & Background
`DocumentRetriever.search_graph` in `handler/tools/document_retriever.py` currently queries `GraphStoreHelper.find_related_chunks` when Neo4j is configured, and `eval/six_layer_eval.py` evaluates end-to-end metrics using `eval/golden_set.json` without an isolated multi-hop GraphRAG vs vector-only benchmark.

## 2. System Architecture & Component Interaction
```mermaid
flowchart LR
  Q["Query + user_context + mode"] --> DR["DocumentRetriever.search_graph"]
  DR -->|"mode=legacy"| NG_LEG["self.graph_store_helper (legacy equivalence)"]
  DR -->|"mode=local/global/dual"| NG["self.graph_store_helper (reused)"]
  DR -->|"mode=local/global/dual"| LR["self.lightrag_pilot (local + global RRF k_rrf=60)"]
  NG --> FUSE["RRF Fusion (k_rrf=60, w=1.0) & Dedup (doc_id|source|sha256)"]
  LR --> FUSE
  FUSE --> GATE["Fail-Closed Filter (status==INDEXED & acl_groups)"]
  GATE --> OUT["Top-k Filtered Documents"]
```

## 3. Interface Contracts & Data Models
- `LightRAGPilot`:
  - `from_documents(cls, docs: List[Document], relations: Optional[List[Tuple[str, str, str]]] = None) -> LightRAGPilot`
  - `index_documents(docs: List[Document], relations: Optional[List[Tuple[str, str, str]]] = None) -> None`
  - `retrieve(query: str, mode: str = "dual", top_k: int = 5, user_context: Optional[Dict[str, Any]] = None) -> List[Document]`
  - RRF fusion: `score(d) = sum(1.0 / (k_rrf + rank_i))` with `k_rrf=60`, dedup key `metadata.get("doc_id") or metadata.get("source") or sha256(page_content)`.
- `DocumentRetriever`:
  - `__init__(..., lightrag_pilot: Optional[LightRAGPilot] = None)`
  - `search_graph(self, query: str, max_documents: int = 5, mode: str = "legacy", user_context: Optional[Dict[str, Any]] = None) -> List[Document]`
- `eval/multihop_golden_set.json`:
  - `{ "corpus": [...], "relations": [...], "queries": [{ "id", "category", "tier", "complexity", "query", "expected_doc_ids", "hops" }] }` (queries aligned with `eval/golden_set.json`; consumed only by `eval/graph_vs_vector_benchmark.py`, not `SixLayerEvaluator.evaluate_all`).
- `eval/graph_vs_vector_benchmark.py`:
  - `run_graph_vs_vector_benchmark(golden_path: Optional[str] = None, top_k: int = 5, k_rrf: int = 60) -> Dict[str, Any]` returning `{"vector_only": {"recall_at_k": float, "mrr": float}, "graph_hybrid": {"recall_at_k": float, "mrr": float}, "top_k": int, "k_rrf": int, "passed": bool}`.

## 4. Security & Governance
- **Fail-closed Status (Pilot + Fused `search_graph`)**: Unconditionally requires `metadata.get("status") == "INDEXED"`; documents missing `status` or marked `QUARANTINED`/`ARCHIVED` are excluded from both `LightRAGPilot` and fused `graph_store_helper` outputs in `mode in {"dual", "local", "global"}`.
- **Fail-closed ACL (Intentionally Stricter than `build_qdrant_acl_filter`)**: Documents must declare non-empty `acl_groups`; absent/empty `acl_groups` is denied. `user_context=None/{}` or empty `acl_groups` only accesses documents with `"public"` in `acl_groups`. Non-empty `user_context["acl_groups"]` accesses `"public"` or intersecting groups.
- **Client Lifecycle**: Reuses `self.graph_store_helper` on `DocumentRetriever`; never instantiates Neo4j/Qdrant clients per request.

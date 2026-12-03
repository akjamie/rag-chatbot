# Technical Design: lightrag-multihop-graph-benchmark

> Requirement: "Phase 4: LightRAG dual-level retrieval pilot and multi-hop golden-set benchmark proving GraphRAG beats vector-only"

## 1. Context & Background
`DocumentRetriever.search_graph` in `handler/tools/document_retriever.py` currently queries `GraphStoreHelper.find_related_chunks` when Neo4j is configured, and `eval/six_layer_eval.py` evaluates end-to-end metrics using `eval/golden_set.json` without an isolated multi-hop GraphRAG vs vector-only benchmark.

## 2. System Architecture & Component Interaction
```mermaid
flowchart LR
  Q["Query + user_context + mode"] --> DR["DocumentRetriever.search_graph"]
  DR -->|"mode=legacy or pilot=None"| NG["self.graph_store_helper (reused)"]
  DR -->|"mode=local/global/dual"| LR["LightRAGPilot (local + global RRF k=60)"]
  NG --> FUSE["RRF Fusion (k=60, w=1.0) & Dedup (doc_id|source|sha256)"]
  LR --> FUSE
  FUSE --> OUT["Top-k INDEXED + ACL-filtered Documents"]
```

## 3. Interface Contracts & Data Models
- `LightRAGPilot`:
  - `index_documents(docs: List[Document], relations: Optional[List[Tuple[str, str, str]]] = None) -> None`
  - `retrieve(query: str, mode: str = "dual", top_k: int = 5, user_context: Optional[Dict[str, Any]] = None) -> List[Document]`
  - RRF fusion: `score(d) = sum(1.0 / (60 + rank_i))`, dedup key `metadata.get("doc_id") or metadata.get("source") or sha256(page_content)`.
- `DocumentRetriever.search_graph(self, query: str, max_documents: int = 5, mode: str = "legacy", user_context: Optional[Dict[str, Any]] = None) -> List[Document]`
- `eval/multihop_golden_set.json`:
  - `{ "corpus": [...], "relations": [...], "queries": [{ "id", "category", "tier", "complexity", "query", "expected_doc_ids", "hops" }] }` (aligned with `eval/golden_set.json`).
- `eval/graph_vs_vector_benchmark.py`:
  - `run_graph_vs_vector_benchmark(golden_path: Optional[str] = None, top_k: int = 5) -> Dict[str, Any]` returning `{"vector_only": {"recall_at_k": float, "mrr": float}, "graph_hybrid": {"recall_at_k": float, "mrr": float}, "passed": bool}`.

## 4. Security & Governance
- **Fail-closed Status**: Unconditionally requires `metadata.get("status") == "INDEXED"`; documents missing `status` or marked `QUARANTINED`/`ARCHIVED` are excluded.
- **Fail-closed ACL**: Documents must declare `acl_groups`; absent/empty `acl_groups` is denied. `user_context=None/{}` or empty `acl_groups` only accesses documents with `"public"` in `acl_groups`. Non-empty `user_context["acl_groups"]` accesses `"public"` or intersecting groups.
- **Client Lifecycle**: Reuses `self.graph_store_helper` on `DocumentRetriever`; never instantiates Neo4j/Qdrant clients per request.

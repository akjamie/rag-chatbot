# Technical Design: lightrag-multihop-graph-benchmark

> Requirement: "Phase 4: LightRAG dual-level retrieval pilot and multi-hop golden-set benchmark proving GraphRAG beats vector-only"

## 1. Context & Background
`DocumentRetriever.search_graph` in `handler/tools/document_retriever.py` currently only queries `GraphStoreHelper.find_related_chunks` when Neo4j is configured, and `eval/six_layer_eval.py` evaluates end-to-end metrics without an isolated multi-hop GraphRAG vs vector-only benchmark.

## 2. System Architecture & Component Interaction
```mermaid
flowchart LR
  Q["Query + user_context"] --> DR["DocumentRetriever.search_graph(mode='dual')"]
  DR --> NG["GraphStoreHelper (Neo4j, optional)"]
  DR --> LR["LightRAGPilot (local entity + global theme RRF)"]
  NG --> FUSE["Deduplicate & RRF Fusion"]
  LR --> FUSE
  FUSE --> OUT["Top-k Indexed + ACL-filtered Documents"]
```

## 3. Interface Contracts & Data Models
- `LightRAGPilot`:
  - `index_documents(docs: List[Document], relations: Optional[List[Tuple[str, str, str]]] = None) -> None`
  - `retrieve(query: str, mode: str = "dual", top_k: int = 5, user_context: Optional[Dict[str, Any]] = None) -> List[Document]`
- `DocumentRetriever.search_graph(self, query: str, max_documents: int = 5, mode: str = "dual", user_context: Optional[Dict[str, Any]] = None) -> List[Document]`
- `eval/graph_vs_vector_benchmark.py`:
  - `run_graph_vs_vector_benchmark(golden_path: Optional[str] = None, top_k: int = 5) -> Dict[str, Any]` returning `{"vector_only": {"recall_at_k": float, "mrr": float}, "graph_hybrid": {"recall_at_k": float, "mrr": float}, "passed": bool}`.

## 4. Security & Governance
- Enforces `metadata["status"] == "INDEXED"` when `status` is present (excludes `QUARANTINED`/`ARCHIVED`).
- When `user_context` is provided, enforces fail-closed `acl_groups` intersection (`public` or matching group).

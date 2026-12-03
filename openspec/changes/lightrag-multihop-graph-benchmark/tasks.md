# Tasks: lightrag-multihop-graph-benchmark

- [ ] 1.1 Implement `handler/tools/lightrag_pilot.py` (`LightRAGPilot` with deterministic `relations=None` extraction, `local`/`global`/`dual` RRF `k=60` retrieval, and unconditional fail-closed `status == "INDEXED"` + `acl_groups` filtering). (test: tests/test_lightrag_multihop_benchmark.py)
- [ ] 1.2 Integrate `LightRAGPilot` into `DocumentRetriever.search_graph` in `handler/tools/document_retriever.py` with `mode="legacy"` default, `user_context`, RRF fusion (`k=60`), dedup (`doc_id|source|sha256`), and `None` fallback. (test: tests/test_lightrag_multihop_benchmark.py)
- [ ] 1.3 Add committed fixture `eval/multihop_golden_set.json` (aligned with `eval/golden_set.json` schema) and `eval/graph_vs_vector_benchmark.py` comparing `vector_only` vs `graph_hybrid` (`Recall@k`, `MRR`). (test: tests/test_lightrag_multihop_benchmark.py)
- [ ] 1.4 Add deterministic unit and benchmark acceptance tests in `tests/test_lightrag_multihop_benchmark.py` and run pytest. (test: tests/test_lightrag_multihop_benchmark.py)

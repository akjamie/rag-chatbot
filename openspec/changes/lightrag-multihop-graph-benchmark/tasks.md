# Tasks: lightrag-multihop-graph-benchmark

- [ ] 1.1 Implement `handler/tools/lightrag_pilot.py` (`LightRAGPilot` with entity-relation/theme indexing, `local`/`global`/`dual` RRF retrieval, and fail-closed `status`/`acl_groups` filtering). (test: tests/test_lightrag_multihop_benchmark.py)
- [ ] 1.2 Integrate `LightRAGPilot` into `DocumentRetriever.search_graph` in `handler/tools/document_retriever.py` with optional `mode` and `user_context` parameters and deduplication. (test: tests/test_lightrag_multihop_benchmark.py)
- [ ] 1.3 Add `eval/multihop_golden_set.json` and `eval/graph_vs_vector_benchmark.py` comparing `vector_only` vs `graph_hybrid` (`Recall@k`, `MRR`). (test: tests/test_lightrag_multihop_benchmark.py)
- [ ] 1.4 Add deterministic unit and benchmark acceptance tests in `tests/test_lightrag_multihop_benchmark.py` and run pytest. (test: tests/test_lightrag_multihop_benchmark.py)

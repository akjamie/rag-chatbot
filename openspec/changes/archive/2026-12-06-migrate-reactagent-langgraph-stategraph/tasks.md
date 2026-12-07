# Tasks: migrate-reactagent-langgraph-stategraph

- [x] 1.1 Create `handler/tools/reranker_adapter.py` (`RerankerAdapter`) and update `config/common_settings.py` `_get_rerank_model` to support `qwen3`, `jina`, `bge`, and `cross-encoder`. (test: tests/handler/test_langgraph_hybrid_rag.py)
- [x] 1.2 Update `handler/tools/document_retriever.py` to support Qdrant `Prefetch(dense + sparse)` + `FusionQuery(Fusion.RRF)` when `search.hybrid_enabled` is true. (test: tests/handler/test_langgraph_hybrid_rag.py)
- [x] 1.3 Create `handler/agent/langgraph_rag.py` (`LangGraphRAGAgent` using `StateGraph`, `PostgresSaver`/`InMemorySaver`, `astream_events(v2)`, structured `citations[]` and `refusal`) and wire into `handler/generic_query_handler.py`. (test: tests/handler/test_langgraph_hybrid_rag.py)
- [x] 1.4 Update `docker-compose.yml` to add `neo4j:5-community` and optional `langfuse` (`profiles: ["observability"]`). (test: tests/handler/test_langgraph_hybrid_rag.py)
- [x] 1.5 Add unit tests in `tests/handler/test_langgraph_hybrid_rag.py` and run full pytest suite + `asdlc verify`. (test: tests/handler/test_langgraph_hybrid_rag.py)

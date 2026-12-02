# Tasks: adaptive-rag-complexity-router-zero-llm

- [x] 1.1 Create `handler/agent/adaptive_router.py` with `classify_query_route` (`direct`/`fast`/`agentic`) and zero-LLM `evaluate_retrieval_crag` (`correct`/`ambiguous`/`incorrect`). (test: tests/handler/test_adaptive_agentic_routing.py)
- [x] 1.2 Update `handler/tools/document_retriever.py` with `build_qdrant_acl_filter(user_context)` pre-filtering (`acl_groups`, `tier`, `sensitivity`, `status == "INDEXED"`) and `search_graph(query)` method. (test: tests/handler/test_adaptive_agentic_routing.py)
- [x] 1.3 Update `handler/agent/langgraph_rag.py` `StateGraph` with `route`, `crag_eval`, bounded `refine` (`max_hops <= 4`), and on-demand `search_graph` integration. (test: tests/handler/test_adaptive_agentic_routing.py)
- [x] 1.4 Add unit tests in `tests/handler/test_adaptive_agentic_routing.py` and run full pytest suite + `asdlc verify`. (test: tests/handler/test_adaptive_agentic_routing.py)

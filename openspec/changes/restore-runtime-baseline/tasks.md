# Tasks: restore-runtime-baseline

## 1. Handler & Runtime
- [x] 1.1 [TEST] Verify handler tests execute ReAct path without `query_process_workflow` import error (AC1) verify: `pytest tests/handler/test_generic_query_handler.py`
  - verify: `pytest tests/handler/test_generic_query_handler.py` -> PASS (8 passed)
- [x] 1.2 [IMPL] Wire `ReActAgent.process_query` and async `handle_async` (offloading sync LLM/DB calls via `asyncio.to_thread`, persisting plain-text `answer` without history duplication) in `handler/generic_query_handler.py` (AC1, AC2) verify: `pytest tests/handler/test_generic_query_handler.py -k async_handler`
  - evidence: `test_async_handler_persistence_and_streaming_routes` -> PASS (`save_conversation` persists plain text `answer`; no `Conversation History:` duplication)
- [x] 1.3 [IMPL] Add Phase-0 simulated SSE `handle_stream` (masked error + guaranteed `[DONE]`), wire `/stream`, add `/api/chat/query` alias, and make `/completion` async in `api/chat_routes.py` (AC3) verify: `pytest tests/handler/test_generic_query_handler.py -k streaming`
  - evidence: `test_async_handler_persistence_and_streaming_routes` -> PASS (FastAPI `TestClient` 200 on `/api/chat/query` and `/stream`; error path masks raw exception and emits `[DONE]`)

## 2. Retriever & Memory
- [x] 2.1 [IMPL] Remove duplicate `DocumentRetriever.run`, unify `top_k`/`relevance_threshold` (without mixing raw `vector_score` distance semantics), guard HyDE, and parallelize multi-query search via shared `ThreadPoolExecutor` (AC2) verify: `pytest tests/handler/test_generic_query_handler.py -k retriever`
  - evidence: `test_single_document_retriever_run_and_non_rewriting_critic` -> PASS (`top_k=2`, `relevance_threshold=0.7`, parallel calls=2)
- [x] 2.2 [IMPL] Eliminate memory double-write in `ReActAgent`, fix `SuggestedQuestionsGenerator` init & `ResponseCritic.description` `ToolArgument` example, and run `ResponseCritic` asynchronously via `asyncio.to_thread` with tracked background task reference (score-only, no rewrite) (AC2) verify: `pytest tests/handler/test_generic_query_handler.py -k react_agent`
  - evidence: `test_react_agent_memory_and_citations_wiring` + `test_single_document_retriever_run_and_non_rewriting_critic` -> PASS (`len(memory.messages)==2` across 2 calls; 260-char response un-truncated)

## 3. Vector Store, Citation Contract & Config
- [x] 3.1 [IMPL] Fix `generate_citations` mapping & active feature flags in `config/common_settings.py`, fix `utils/async_mdc.py` no-op when no running loop, and add pinned/localhost-bound `docker-compose.yml` for PG/Redis/Qdrant (AC1, AC2) verify: `pytest tests/config/ && pytest tests/handler/test_generic_query_handler.py`
  - evidence: `tests/config/test_startup.py` + `test_common_settings.py` + `test_dependencies.py` + `setup_mdc()` -> PASS
- [x] 3.2 [IMPL] Extend `CitationExtractor` output to structured fields (`marker`, `doc_id`, `chunk_id`, `source`, `page_no`, `heading_path`, `snippet`, `score`, `last_validated`) and wire into `ReActAgent._create_query_response` preserving `metadata.tool_outputs` (AC2, AC3) verify: `pytest tests/handler/test_generic_query_handler.py -k citations`
  - evidence: `test_react_agent_memory_and_citations_wiring` -> PASS

## 4. Verification
- [x] 4.1 [TEST] Run full pytest suite and `asdlc test restore-runtime-baseline` (AC1, AC2, AC3, NFR) verify: `asdlc test restore-runtime-baseline`
  - evidence: `pytest tests/ -v` -> PASS (26 passed in 5.69s); `asdlc test restore-runtime-baseline` -> PASS (13 passed in 4.38s, all 3 ACs satisfied; cold startup <= 10s)

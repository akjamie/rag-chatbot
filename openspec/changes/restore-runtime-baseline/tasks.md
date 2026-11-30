# Tasks: restore-runtime-baseline

## 1. Handler & Runtime
- [x] 1.1 [TEST] Verify handler tests execute ReAct path without `query_process_workflow` import error (AC1) verify: `pytest tests/handler/test_generic_query_handler.py`
  - verify: `pytest tests/handler/test_generic_query_handler.py` -> PASS (7 passed)
- [x] 1.2 [IMPL] Wire `ReActAgent.process_query` and async `handle_async` in `handler/generic_query_handler.py` with structured `QueryResponse` (AC1, AC2) verify: `pytest tests/handler/test_generic_query_handler.py`
  - evidence: `QueryHandler.handle_async` + `QueryResponse.to_dict()` verified in `tests/handler/test_generic_query_handler.py` -> PASS
- [x] 1.3 [IMPL] Add `handle_stream` SSE generator in `QueryHandler`, wire `/stream`, add `/api/chat/query` alias, and make `/completion` async in `api/chat_routes.py` (AC3) verify: `pytest tests/handler/test_generic_query_handler.py -k streaming`
  - evidence: `test_streaming_and_api_alias_routes` -> PASS (`/completion`, `/api/chat/query`, `/stream` registered; SSE `token`/`final`/`[DONE]` verified)

## 2. Retriever & Memory
- [x] 2.1 [IMPL] Remove duplicate `DocumentRetriever.run`, unify `top_k`/`relevance_threshold`, guard HyDE, and parallelize multi-query vector search (AC2) verify: `pytest tests/handler/test_generic_query_handler.py -k retriever`
  - evidence: `test_single_document_retriever_run_and_non_rewriting_critic` -> PASS
- [x] 2.2 [IMPL] Eliminate memory double-write in `ReActAgent`, fix `SuggestedQuestionsGenerator` init, and make `ResponseCritic` async score-only without 200-char rewrite (AC2) verify: `pytest tests/handler/test_generic_query_handler.py`
  - evidence: `features.critic_rewrite` defaults to `False`; `features.async_critic` runs non-blocking `_run_async_critic`

## 3. Vector Store, Citation Contract & Config
- [x] 3.1 [IMPL] Fix `generate_citations` mapping & add feature flags in `config/common_settings.py`, fix `utils/async_mdc.py` event loop handling, and add `docker-compose.yml` for PG/Redis/Qdrant (AC1, AC2) verify: `pytest tests/config/`
  - evidence: `tests/config/test_startup.py` + `test_common_settings.py` + `test_dependencies.py` -> PASS
- [x] 3.2 [IMPL] Extend `CitationExtractor` output to structured fields (`marker`, `doc_id`, `chunk_id`, `source`, `page_no`, `heading_path`, `snippet`, `score`, `last_validated`) and wire into `ReActAgent._create_query_response` (AC2, AC3) verify: `pytest tests/handler/test_generic_query_handler.py`
  - evidence: `test_single_document_retriever_run_and_non_rewriting_critic` -> PASS

## 4. Verification
- [x] 4.1 [TEST] Run full pytest suite and `asdlc test restore-runtime-baseline` (AC1, AC2, AC3, NFR) verify: `asdlc test restore-runtime-baseline`
  - evidence: `asdlc test restore-runtime-baseline` -> PASS (12 passed in 6.42s, all 3 ACs satisfied; cold startup <= 10s)

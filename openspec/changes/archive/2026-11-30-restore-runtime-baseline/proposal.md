# Proposal: Restore Runtime Baseline (Phase 0 止血)

## Why
The RAG backend is in a **half-migration** state: `QueryHandler` still imports a deleted workflow module (`handler.workflow.query_process_workflow`), the `/stream` route calls a missing `handle_stream`, `document_retriever` defines two conflicting `run` methods, the HyDE branch references an undefined `self.hypothetical_generator`, the PG vector-store branch calls an undefined `self.embeddings`, and citation/refusal/critic/suggestion post-processing is not wired into the agent. Before any feature work (eval, retrieval upgrade, ingestion upgrade), the runtime must boot, answer, stream, and cite correctly.

## What Changes
- **Phase 0 fixes**: fix handler import + wire `ReActAgent`; add `handle_stream` or remove `/stream`; single retriever `run`; define/remove HyDE; inject `embeddings` in PG branch; wire citations + suggestions; async critic; eliminate memory double-write; extend citation fields; add config flags; fix `generate_citations` mapping and rerank return type.
- **Phase 0 scope**: only enough to reach a green baseline (`pytest` green, `/api/chat/query` and `/stream` functional, cold start ≤ 10 s).

## Capabilities
- **Runtime Integrity**: bootable service, working query path, working streaming.
- **Structured Answer Contract**: answer + citations + suggested questions + metadata.

## Impact
- **Codebase**: `handler/generic_query_handler.py`, `api/chat_routes.py`, `handler/tools/document_retriever.py`, `handler/tools/citation_extractor.py`, `handler/tools/response_critic.py`, `handler/agent/react_agent.py`, `config/common_settings.py`, `preprocess/store/vector_store_helper.py`, `tests/`.

## Out of Scope
- UI redesign; provider re-optimization; retry middleware; full graph rebuild.

## Dependencies & Assumptions
- Depends on completed lib upgrade change (`update-dependencies-get-related-libs`) being green.
- Assumes LangChain 1.4.9 / langchain-core 1.7.6 runnables (`invoke`, `ainvoke`, `stream`, `astream`).

## Test Strategy
- `pytest -W error::DeprecationWarning tests/handler/test_generic_query_handler.py` (no deprecation failures).
- `pytest tests/config/test_startup.py` (cold start ≤ 10 s).
- `pytest tests/handler/test_reranker.py`.
- `pytest tests/handler/test_react_agent.py` (citations/suggestions).
- `pytest tests/config/test_dependencies.py`.
- `pytest tests/test_smoke.py`.

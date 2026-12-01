# Technical Design: Restore Runtime Baseline (Phase 0 止血)

## Architecture & Component Interaction
```mermaid
flowchart TD
    Client[REST Client / Frontend] -->|HTTP| FastAPI[FastAPI App]
    FastAPI --> QueryHandler[GenericQueryHandler]
    QueryHandler --> ReActAgent[ReActAgent]
    ReActAgent --> Retriever[DocumentRetriever]
    Retriever --> VectorStore[(Qdrant/Postgres)]
    ReActAgent --> LLM[LLM Providers]
    ReActAgent --> Post[Citation & Suggestion Post-Process]
    QueryHandler --> Response[QueryResponse]
```

## Interface Contracts & Schemas
- Query handler returns `{answer, citations[], suggested_questions, metadata}` for domain queries.
- Streaming endpoint emits structured chunks; final chunk includes full answer, citations, and suggested questions.

## Security & Operational NFRs
- Cold startup ≤ 10 s; no deprecated LangChain runnable usage.

## Out of Scope
- Retry middleware, database migrations, UI redesign.

## Test Strategy
- pytest suites: `tests/config/test_dependencies.py`, `tests/config/test_startup.py`, `tests/handler/test_generic_query_handler.py`, `tests/handler/test_reranker.py`, `tests/handler/test_react_agent.py`, `tests/test_smoke.py`.

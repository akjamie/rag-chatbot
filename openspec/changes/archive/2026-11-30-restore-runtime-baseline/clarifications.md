# Clarifications: restore-runtime-baseline

> Requirement: "restore the rag runtime baseline so the query handler, retriever, streaming endpoint, and response contracts are executable and testable before further feature work"

## Settled decisions
- Keep `ReActAgent` as the orchestration core; no rewrite to custom loop in Phase 0 (LangGraph `StateGraph` migration is scheduled in Phase 2).
- Remove the duplicate retriever `run` implementation and disable/guard the HyDE branch by default.
- Make `ResponseCritic` score-only and non-rewriting by default (`_enhance_response` disabled).
- Provide `/api/chat/query` route alias alongside `/completion` and implement `handle_stream` for `/stream`.
- Provision local PostgreSQL + Redis via `docker-compose.yml` for runtime and test verification.

## Risks
- Runtime fixes may reveal further dependency-compat issues after LangChain 1.4.9 upgrade; each fix must be verified under `-W error::DeprecationWarning`.

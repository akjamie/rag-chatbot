# Changelog

## [2.1.0] - 2026-12-24

### Added
- **Knowledge Gap Flywheel MVP**: Added `observability/feedback_flywheel.py` (`LANGFUSE_FLYWHEEL_ENABLED=true` by default) to export thumbs-down feedback, `zero_docs`, and `refusal` signals into Langfuse v3 (`rag-knowledge-gaps` dataset + trace scores) with auto-dataset creation, L0 query normalization, single-row `metadata.reasons[]` merging, PII/secret redaction, and non-blocking 3s-timeout daemon dispatch.
- **Event-Driven Streaming Status**: Added `_STATUS_CALLBACK` `ContextVar` in `LangGraphRAGAgent` and `status_queue` in `QueryHandler` to emit real-time `event: status` updates (`Searching knowledge base...`, `Refining search query...`, `Searching the web...`) for non-debug users while keeping technical `event: trace` frames strictly admin-only.
- **Unified Langfuse v3 Waterfall Tracing & Feedback Loop**: Upgraded `observability/otel_tracer.py` with `ContextVar` parent-child trace propagation (`traceId` / `parentSpanId`), deterministic `trace_id_for_request()`, async bounded `_AsyncBatchSender`, `x-langfuse-ingestion-version: 4`, Langfuse v3 `/api/public/scores` export, and full nested spans across `ReActAgent` & `LangGraphRAGAgent`. Reuses shared Langfuse v3 stack from `code-review-orchestrator/docker-compose.langfuse.yml`.
- **LangGraph Feature Parity++**: Added `web_search` CRAG fallback node (`TavilyWebSearch`), unified KB+web citations, background `ResponseCritic` (now supporting both `dict` and `Document`), `preferences` (`language`/`style`/`format`) with recency tail directives, and native token-by-token `llm.astream()` streaming.
- **Hardening E2E Test Suite**: Added `tests/e2e/test_rag_hardening_e2e.py`, `tests/observability/test_feedback_flywheel.py`, and `tests/utils/test_logging_context.py`.
- **Environment Templates**: Added secret-free `.env.example` across all 4 workspace repos.

### Changed
- **Fail-Closed Auth, CORS & Full-Path ACL**: Defaulted `AUTH_MODE` to `oidc` (invalid values return `503`), propagated `groups` & `tenant_id` via `AuthUser.to_user_context()`, enforced `status=='INDEXED'` + ACL across Qdrant dense/sparse/HyDE/Neo4j/LightRAG paths, and replaced wildcard CORS with `CORS_ALLOWED_ORIGINS`.
- **Process-Wide Offline Model Caching**: Cached `embedding` (BGE-M3), `rerank` (`bge-reranker-v2-m3`), `tokenizer`, `Neo4j` driver (5s timeout), and `spaCy` across requests in `config/common_settings.py`.
- **Canonical ID Generation**: Unified `new_session_id()` (`sess_<ulid>`) and `new_request_id()` (`req_<ulid>`) across `LoggingContextMiddleware` and `api/chat_routes.py`.
- **SSE Enterprise Hardening & Option C Trace Decoupling**: Added `X-Accel-Buffering: no`, `Cache-Control: no-cache`, `Connection: keep-alive`, and 10s `: keep-alive` heartbeats; always persist lightweight `trace_summary` + `trace_id` in `turn_metadata`; gated live SSE `trace` frames behind `user.role == "admin"`.
- **Six-Layer Eval Upgrade**: Added CJK tokenization, inline `[n]` citation attribution scoring, optional LLM `judge_fn`, zero-tolerance `acl_leak_rate` gate, bilingual/ACL golden set cases, and `--predictions` live eval flag.
- **Container & Config Hygiene**: Removed dead `tools.web_search.enabled` flag from `config/app.yaml`, removed hardcoded Keycloak proxy defaults from `docker-compose.yml`, updated `Dockerfile` (port `8000`, non-root `appuser`, `HEALTHCHECK`), cleaned `README.md`, and removed duplicate Langfuse v2 profile from `docker-compose.yml`.

### Fixed
- Fixed `set_context()` in `utils/logging_util.py` wiping existing MDC fields on incremental updates, extended `LoggingContextMiddleware` to cover `/chat/stream` and `api/chat/query`, and preferred verified `request.state.user_id`.
- Fixed drifted trace/RBAC unit test assertions in `tests/handler/test_reactagent_and_debug_trace.py`.
- Short-circuited blind multi-hop `refine` retries on `0`-doc KB retrieval in `LangGraphRAGAgent._route_after_crag` (eliminating ~22s wasted latency on out-of-KB queries).
- Moved `citation_extractor`, `suggested_questions_generator`, and `_get_langgraph_agent` off the asyncio event loop (`asyncio.to_thread`), and fixed `SuggestedQuestionsGenerator` preamble filtering & Chinese/English language matching.
- Isolated `pytest` in `tests/conftest.py` (`OBSERVABILITY_PROVIDERS=none`, `LANGFUSE_FLYWHEEL_ENABLED=false`, `AUTH_MODE=demo`) so tests never pollute live Langfuse or fail on local `.env` OIDC settings.
- Fixed `DocumentRetriever` hybrid-to-dense ACL-filtered fallback and `ResponseCritic._format_context` for `dict` web results and `Document.page_content`.
- Removed the hardcoded `200 characters` truncation cap in `ResponseCritic`.

## [2.0.0] - 2026-12-21

### Added
- **Unified Docker Compose Infrastructure**: Consolidated `postgres` (configurable `POSTGRES_IMAGE` / `POSTGRES_PORT`, default `5433`, PG16/PG18 compatible `PGDATA`), `qdrant`, `neo4j`, and optional `keycloak` (`profiles: ["oidc"]`) into `docker-compose.yml` with persistent volumes (`postgres_data`, `qdrant_data`, `neo4j_data`, `keycloak_data`).
- **Enterprise OIDC + Keycloak Identity Broker**: Pre-configured `rag-portal` realm (`displayName: AI Workspace`) with Google (OIDC) and GitHub (OAuth 2.0 bridged to OIDC) identity providers, PKCE `S256` public clients (`rag-chatbot-ui`, `rag-kb-ui`), `basic` scope + explicit `oidc-sub-mapper`, `groups` mapper (`rag-admins`), and strict SSO-only defaults (`users: []`).
- **Least-Privilege Auth Hardening**: Added `GET /auth/me`, multi-audience `OIDC_AUDIENCE` validation, mandatory `sub` claim check, and `Depends(get_current_user)` enforcement across `/v1/conversations/*`, `/chat/completion`, `/chat/stream`, and `/chat/histories/*` (ignoring client-supplied `X-User-Id` / `X-User-Role` headers in `oidc` mode while preserving `demo` mode).
- **V2 Conversation Architecture**: Added `conversations`, `messages`, `runs`, and `conversation_summaries` tables, `/v1/conversations/*` API routes, and `SessionContextManager` sliding window + summarization.
- **Security Test Suite**: Added `tests/config/test_oidc_security.py`.

### Changed
- **Dynamic Streaming Status**: Removed premature hardcoded `"Searching knowledge sources..."` SSE status event in `handler/generic_query_handler.py`; status labels now follow actual execution trace nodes (`Understanding query...`, `Searching knowledge base...`, `Searching the web...`, `Thinking...`, `Streaming response...`).
- **Retrieval Performance**: Disabled unnecessary `query_expansion_enabled` and `hypothetical_answer_enabled` calls by default and added thread-safe singleton locking for BGE-M3.

### Fixed
- Configured `KC_SPI_CONNECTIONS_HTTP_CLIENT_DEFAULT_PROXY_MAPPINGS` in `docker-compose.yml` so Keycloak 26's Apache HTTP client routes IdP token/profile callbacks through the host proxy in non-TUN environments.
- Migrated all 8 PostgreSQL tables onto the dedicated `rag-chatbot-postgres` container (`127.0.0.1:5433`).

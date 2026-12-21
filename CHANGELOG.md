# Changelog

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

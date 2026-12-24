# rag-chatbot

RAG chatbot backend built with FastAPI, LangGraph, BGE-M3 hybrid retrieval (Qdrant), Neo4j GraphRAG, Keycloak OIDC, PostgreSQL, and Langfuse v3 observability.

> **Project status**: Internal Pilot / POC (`v2.1.0`). The core retrieval, streaming, ACL filtering, and observability pipeline works end-to-end; several production-hardening items are intentionally deferred (see [Current Limitations](#current-limitations)).

![rag-hl-flow.png](readme%2Frag-hl-flow.png)

## Workspace Repositories

| Repository | Role | Default Dev Port |
| --- | --- | :---: |
| **`rag-chatbot`** (this repo) | Query API, LangGraph/ReAct orchestration, hybrid retrieval, tracing & flywheel | `8000` |
| `rag-chatbot-doc-preprocess` | Document parsing, chunking, BGE-M3 indexing, Neo4j ingestion, Playground API | `8001` |
| `rag-chatbot-ui` | React 19 + MUI v6 chat interface (OIDC PKCE, SSE streaming, citations) | `5173` |
| `rag-kb-ui` | Knowledge Base management & retrieval playground UI | `5174` |

## Core Design

### 1. Query Pipeline (`LangGraphRAGAgent`)
Default engine (`features.use_langgraph: true` in `config/app.yaml`):

```text
route -> retrieve (Qdrant dense+sparse + RRF + BGE rerank + Neo4j graph)
      -> crag_eval -> [refine (if docs exist & weak)]
                   -> [web_search fallback (if 0 docs & non-strict)]
      -> generate (native llm.astream())
      -> postprocess (citations, follow-ups, trace_summary, flywheel gap hook)
```

- When internal retrieval returns **0 docs**, blind multi-hop `refine` retries are short-circuited straight to `web_search` fallback or refusal.
- CPU-heavy / blocking calls (`citation_extractor`, `suggested_questions_generator`, model loading) are offloaded via `asyncio.to_thread()` or cached process-wide in `config/common_settings.py`.
- User preferences (`style`, `language`) are passed via a `ContextVar` and reinforced at the tail of the final prompt.

### 2. Streaming, Live Status & IDs
- Primary chat endpoint: **`POST /chat/stream`** (SSE with `X-Accel-Buffering: no` and 10s `: keep-alive` heartbeats).
- **Event-driven progress status**: `_node_retrieve`, `_node_refine`, and `_node_web_search` emit lightweight `event: status` updates only when that node actually runs. Direct greetings (`route == "direct"`) go straight to `Thinking... -> Streaming response...`.
- **Admin-only debug trace**: Technical `event: trace` frames are emitted only when `debug=true` **and** `user.role == "admin"`.
- **Canonical IDs**: Generated with ULID via `utils/id_util.py` (`new_session_id()` -> `sess_<ulid>`, `new_request_id()` -> `req_<ulid>`). `user_id` comes from the verified OIDC JWT (`sub` claim) when `AUTH_MODE=oidc`.
- **MDC Logging**: `utils/logging_util.py` merges incremental `set_context()` updates within a request and clears context in `finally` (`LoggingContextMiddleware` covers `chat/completion`, `chat/stream`, and `api/chat/query`).

### 3. Auth & ACL
- `AUTH_MODE` defaults to `oidc` (invalid values fail closed with `503`). Set `AUTH_MODE=demo` only for local dev/testing.
- Qdrant (dense, sparse, HyDE fallback) and Neo4j queries enforce `status == 'INDEXED'` and `acl_groups` / `tenant_id` filtering derived from `AuthUser.to_user_context()`.
- CORS is restricted via `CORS_ALLOWED_ORIGINS`.

### 4. Observability & Knowledge Gap Flywheel (Langfuse v3)
- Reuses the shared **Langfuse v3** stack at `http://localhost:3000` (from `code-review-orchestrator/docker-compose.langfuse.yml`).
- `observability/otel_tracer.py` propagates parent-child spans via `ContextVar` and derives a deterministic 32-hex `trace_id = sha256(request_id)[:32]` so later feedback attaches cleanly to the original trace without extra DB columns.
- **Knowledge Gap Flywheel MVP** (`observability/feedback_flywheel.py`, enabled by default via `LANGFUSE_FLYWHEEL_ENABLED=true`):
  - Thumbs-up (`liked=true`): sends `user_feedback=1` score only.
  - Thumbs-down (`liked=false`), `zero_docs`, and `refusal`: sends scores and upserts into Langfuse dataset `rag-knowledge-gaps` (auto-created once per process).
  - Deduplicates per normalized query (`NFKC` + lowercase + collapsed whitespace + stripped edge punctuation -> `gap_<sha256[:16]>`) and merges multiple triggers into `metadata.reasons[]`.
  - Redacts emails, phone numbers, API keys, and Bearer tokens, truncates to 500 chars, and exports on a background daemon thread (3s timeout; warnings only on failure).
  - `pytest` disables both tracing and flywheel in `tests/conftest.py` (`OBSERVABILITY_PROVIDERS=none`, `LANGFUSE_FLYWHEEL_ENABLED=false`).

## Quick Start

### 1. Environment Variables
Copy `.env.example` to `.env` and fill in your values (never commit `.env`):
```powershell
Copy-Item .env.example .env
```

Key variables:
- `AUTH_MODE=oidc` (or `demo` for local dev without Keycloak)
- `CORS_ALLOWED_ORIGINS`
- `POSTGRES_PORT` (`5433`), `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_DB`
- `QDRANT_URL` (`http://127.0.0.1:6333`), `NEO4J_URI` (`bolt://127.0.0.1:7687`)
- `DASHSCOPE_API_KEY`, `TAVILY_API_KEY`
- `OBSERVABILITY_PROVIDERS=langfuse`, `LANGFUSE_BASE_URL`, `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`
- `LANGFUSE_FLYWHEEL_ENABLED=true` (set `false` to disable flywheel export)

### 2. Infrastructure (Docker Compose)
```powershell
docker compose up -d postgres redis qdrant neo4j

# Optional Keycloak OIDC broker
docker compose --profile oidc up -d keycloak
```
See [docker/keycloak/README.md](docker/keycloak/README.md) for realm and IdP setup.

### 3. Database Initialization
Run the SQL scripts under `config/db/`:
- `conversation_history.sql`
- `conversation_history_v2.sql`
- `distributed_lock.sql`

### 4. Run Backend
```powershell
venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000
```

## Testing & Evaluation
```powershell
venv\Scripts\python.exe -m pytest tests -q
venv\Scripts\python.exe scripts/run_eval_gate.py --max-regression 0.02
```
Note: `eval/golden_set.json` currently contains 7 static snapshot cases (factual, comparison, multi-doc, refusal, freshness, bilingual CJK, and ACL isolation). `acl_leak_rate` has a zero-tolerance gate (`0.0`).

## Current Limitations
Be aware of these gaps before deploying to multi-replica production:
- **In-process models**: BGE-M3 embedding and `bge-reranker-v2-m3` run inside the FastAPI process on CPU (an experimental TEI split was tested and rolled back to keep local Docker RAM under 8 GB). Heavy concurrent reranking still competes for CPU/GIL.
- **No rate limiting / circuit breakers**: Upstream LLM and search calls do not yet enforce per-user Redis quotas or concurrency limits.
- **No Alembic migrations**: Schema changes are applied via SQL scripts under `config/db/`.
- **Health endpoint is basic**: Only `GET /health` exists (no separate `/livez` and `/readyz` dependency checks).
- **Checkpointer fallback**: `AsyncPostgresSaver` is wired in code when `langgraph.checkpoint.postgres` is installed and `POSTGRES_URI` is set; otherwise it falls back to `InMemorySaver`.
- **Flywheel Phase 2 pending**: Automatic gap capture is live, while weekly scheduled Langfuse Dataset evaluation runs are not yet automated.
- **Known venv mismatch**: `tests/handler/test_reranker.py::test_flag_reranker_import` may fail depending on the installed `FlagEmbedding` / `transformers` pair.

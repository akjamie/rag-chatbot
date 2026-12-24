# rag-chatbot

RAG chatbot backend built with FastAPI, LangGraph, BGE-M3 hybrid retrieval (Qdrant), Neo4j GraphRAG, Keycloak OIDC, PostgreSQL, and Langfuse v3 observability.

> **Status**: Internal Pilot / POC (`v2.1.0`). Core retrieval, streaming, ACL filtering, and observability work end-to-end; see [Current Limitations](#current-limitations) for production-hardening gaps.

---

## System Topology

```mermaid
flowchart LR
    UI["rag-chatbot-ui<br/>(React 19, :5173)"] -->|POST /chat/stream<br/>JWT Bearer| API["rag-chatbot<br/>(FastAPI, :8000)"]
    KBUI["rag-kb-ui<br/>(React 19, :5174)"] -->|REST / Playground| PRE["doc-preprocess<br/>(FastAPI, :8001)"]

    API <--> KC["Keycloak OIDC<br/>(:8080)"]
    PRE <--> KC

    API --> QD["Qdrant<br/>(:6333)"]
    API --> N4["Neo4j<br/>(:7687)"]
    API --> PG["PostgreSQL<br/>(:5433)"]
    API --> LF["Langfuse v3<br/>(:3000)"]
    API --> LLM["DashScope Qwen /<br/>Tavily Web Search"]

    PRE --> QD
    PRE --> N4
    PRE --> PG
```

| Repository | Role | Dev Port |
| --- | --- | :---: |
| **`rag-chatbot`** (this repo) | Query API, LangGraph/ReAct, hybrid retrieval, tracing & flywheel | `8000` |
| `rag-chatbot-doc-preprocess` | Parsing, chunking, BGE-M3 indexing, Neo4j ingestion, Playground API | `8001` |
| `rag-chatbot-ui` | Chat UI (OIDC PKCE, SSE streaming, citations, answer settings) | `5173` |
| `rag-kb-ui` | Knowledge Base management & retrieval playground UI | `5174` |

---

## Core Query Pipeline (`LangGraphRAGAgent`)

Default engine: `features.use_langgraph: true` in `config/app.yaml`.

```mermaid
flowchart TD
    Q["User Query<br/>(sess_&lt;ulid&gt; / req_&lt;ulid&gt;)"] --> R["route"]
    R -->|"direct greeting"| G["generate<br/>(native llm.astream)"]
    R -->|"domain query"| RET["retrieve<br/>Qdrant dense+sparse + RRF<br/>+ BGE rerank + Neo4j ACL"]
    RET --> EV["crag_eval<br/>(score check:<br/>correct / ambiguous / incorrect)"]
    EV -->|"correct"| G
    EV -->|"ambiguous / low-score &amp; docs &gt; 0"| REF["refine<br/>(query rewrite)"] --> RET
    EV -->|"incorrect, 0 docs &amp; non-strict"| WEB["web_search fallback<br/>(Tavily)"] --> G
    EV -->|"0 docs &amp; strict<br/>(returns refusal inside generate)"| G
    G --> POST["postprocess<br/>citations, follow-ups,<br/>trace_summary, flywheel"]
```

- **Zero wasted retries**: `0`-doc KB retrieval skips multi-hop `refine` and goes straight to `web_search` or `refusal`.
- **Event-driven SSE status**: `_node_retrieve`, `_node_refine`, and `_node_web_search` emit lightweight `event: status` frames only when executed. Technical `event: trace` frames stay strictly admin-only (`debug=true` + `role == "admin"`).
- **Caching & non-blocking I/O**: BGE-M3 embedding, reranker, tokenizer, Neo4j driver (5s timeout), and spaCy are cached process-wide; blocking helpers run via `asyncio.to_thread()`.
- **Auth & ACL**: `AUTH_MODE` defaults to `oidc` (`503` on invalid values). Qdrant and Neo4j enforce `status == 'INDEXED'` plus `acl_groups` / `tenant_id` filtering.

---

## Request IDs, Tracing & Knowledge Gap Flywheel

```mermaid
sequenceDiagram
    participant U as Browser UI
    participant B as rag-chatbot
    participant PG as PostgreSQL
    participant LF as Langfuse v3

    U->>B: POST /chat/stream (Bearer JWT)
    Note over B: sess_&lt;ulid&gt;, req_&lt;ulid&gt;<br/>trace_id = sha256(req_id)[:32]
    B-->>U: SSE status / token / final
    B->>PG: Save message + request_id
    B--)LF: Async OTLP spans (chat.stream tree)
    opt zero_docs or refusal
        B--)LF: Upsert rag-knowledge-gaps<br/>(L0 dedup + PII redacted)
    end
    Note over U,LF: Minutes later...
    U->>B: PATCH .../req_id/like {liked: false}
    B->>PG: Update liked=false
    B--)LF: Recompute same trace_id<br/>score=0 + merge reasons[]
```

- **Deterministic linking**: `trace_id = sha256(request_id)[:32]` attaches later feedback directly to the original trace with no extra DB column.
- **MDC logging**: `utils/logging_util.py` merges incremental `set_context()` updates within a request and clears in `finally`.
- **Flywheel MVP** (`observability/feedback_flywheel.py`, `LANGFUSE_FLYWHEEL_ENABLED=true`): auto-creates `rag-knowledge-gaps`, masks emails/phones/API keys, merges multiple triggers into `metadata.reasons[]`, and exports on a daemon thread (`3s` timeout, warning-only on failure).
- **Test isolation**: `tests/conftest.py` pins `OBSERVABILITY_PROVIDERS=none`, `LANGFUSE_FLYWHEEL_ENABLED=false`, and `AUTH_MODE=demo`.

---

## Quick Start

```powershell
# 1. Configure env (never commit .env)
Copy-Item .env.example .env

# 2. Start core stores (optional: --profile oidc up -d keycloak)
docker compose up -d postgres redis qdrant neo4j

# 3. Run SQL init scripts under config/db/
#    conversation_history.sql | conversation_history_v2.sql | distributed_lock.sql

# 4. Run API server
venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000
```

## Testing & Eval Gate

```powershell
venv\Scripts\python.exe -m pytest tests -q
venv\Scripts\python.exe scripts/run_eval_gate.py --max-regression 0.02
```

- `eval/golden_set.json` currently has **7 static snapshot cases** (factual, comparison, multi-doc, refusal, freshness, bilingual CJK, ACL isolation). `acl_leak_rate` is zero-tolerance (`0.0`).
- Langfuse v3 is reused from `code-review-orchestrator/docker-compose.langfuse.yml` (`http://localhost:3000`).

---

## Current Limitations

- **In-process models**: BGE-M3 embedding and `bge-reranker-v2-m3` run inside FastAPI on CPU (an experimental TEI split was rolled back to keep local Docker RAM under 8 GB).
- **No rate limiting / circuit breakers** on LLM or web search calls yet.
- **No Alembic migrations**: schema updates are SQL scripts under `config/db/`.
- **Basic health check**: only `GET /health` exists (no separate `/livez` / `/readyz` probes).
- **Checkpointer fallback**: uses `AsyncPostgresSaver` when installed + configured; otherwise falls back to `InMemorySaver`.
- **Flywheel Phase 2 pending**: gap capture is live; scheduled weekly Langfuse Dataset eval runs are not yet automated.
- **Known venv mismatch**: `tests/handler/test_reranker.py::test_flag_reranker_import` may fail depending on `FlagEmbedding` / `transformers` versions.

# rag-chatbot

Enterprise RAG chatbot service built with FastAPI, LangGraph, BGE-M3 hybrid retrieval (Qdrant), Neo4j GraphRAG, Keycloak OIDC, PostgreSQL V2 conversations, and OpenTelemetry / Langfuse v3 observability.

![rag-hl-flow.png](readme%2Frag-hl-flow.png)

## Supported File Formats
- pdf
- docx
- txt
- csv
- json

## Environment Variables (`.env`)
Configure secrets via `.env` (never commit real keys):

```env
AUTH_MODE=demo
CORS_ALLOWED_ORIGINS=http://localhost:3000,http://localhost:5173,http://127.0.0.1:3000,http://127.0.0.1:5173

# PostgreSQL (dedicated rag-chatbot-postgres container on port 5433)
POSTGRES_HOST=127.0.0.1
POSTGRES_PORT=5433
POSTGRES_DB=rag_chatbot
POSTGRES_USER=postgres
POSTGRES_PASSWORD=<your-password>

# Observability (reuses shared Langfuse v3 from code-review-orchestrator on http://localhost:3000)
OBSERVABILITY_PROVIDERS=langfuse
LANGFUSE_BASE_URL=http://localhost:3000
LANGFUSE_PUBLIC_KEY=<pk-lf-...>
LANGFUSE_SECRET_KEY=<sk-lf-...>
```

## Infrastructure (Docker Compose)
Core stores:
```powershell
docker compose up -d postgres redis qdrant neo4j
```

Optional Keycloak OIDC profile:
```powershell
docker compose --profile oidc up -d keycloak
```
See [docker/keycloak/README.md](docker/keycloak/README.md) for realm & IdP configuration.

### Observability (Langfuse v3)
This repo reuses the shared **Langfuse v3** stack managed in `code-review-orchestrator/docker-compose.langfuse.yml` (served at `http://localhost:3000`, avoiding duplicate Postgres/ClickHouse/MinIO/Redis stacks and port `3000` conflicts).

Create a dedicated `rag-chatbot` project in Langfuse v3 UI, then set `LANGFUSE_BASE_URL`, `LANGFUSE_PUBLIC_KEY`, and `LANGFUSE_SECRET_KEY` in `.env`.

## Database Initialization
Run the SQL scripts under `config/db/`:
- `conversation_history.sql`
- `conversation_history_v2.sql`
- `distributed_lock.sql`

## Running Tests & Eval Gate
```powershell
venv\Scripts\python.exe -m pytest tests -q
venv\Scripts\python.exe scripts/run_eval_gate.py
```

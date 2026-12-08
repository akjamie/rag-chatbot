# Proposal: Establish Six-Layer Eval Harness & OTel-First Pluggable Observability

## Why
Before migrating to LangGraph 1.2, Docling, BGE-M3 hybrid retrieval, and Adaptive-RAG routing (Phase 2/3), we need an objective "ruler" (Six-Layer Evaluation + CI regression gate) and vendor-neutral OpenTelemetry GenAI observability (pluggable to Langfuse or LangSmith via config) so every optimization is measurable and regressions > 2% are blocked.

## What Changes
- **OTel-First Pluggable Observability (`observability/otel_tracer.py`)**: Add `RAGTracer` emitting OpenTelemetry GenAI spans (`route`, `retrieve`, `rerank`, `generate`, `grade`) with `observability.providers` config toggle (`langfuse`, `langsmith`, `both`, `none`) and PII-safe attribute sanitization; wire into `QueryHandler`.
- **Six-Layer Eval Harness (`eval/six_layer_eval.py`, `eval/golden_set.json`, `eval/baseline.json`)**: Compute L0-L5 metrics deterministically offline (and optionally via LLM judge), plus `check_regression_gate(current, baseline, max_regression=0.02)`.
- **CI Gate Script & Workflow**: Add `scripts/run_eval_gate.py` and `.github/workflows/ci.yml` running unit tests + eval regression gate.

## Capabilities
- **OTel-First Pluggable Observability**: Vendor-neutral GenAI span instrumentation switchable between Langfuse and LangSmith by config.
- **Six-Layer Evaluation & Regression Gate**: Automated L0-L5 metrics and >2% regression blocker.

## Impact
- `observability/__init__.py`, `observability/otel_tracer.py`, `eval/__init__.py`, `eval/six_layer_eval.py`, `eval/golden_set.json`, `eval/baseline.json`, `scripts/run_eval_gate.py`, `.github/workflows/ci.yml`, `handler/generic_query_handler.py`, `config/common_settings.py`, `tests/eval/test_eval_and_observability.py`.

## Out of Scope
- LangGraph `StateGraph` migration (Phase 2).
- Hosting/deploying external Langfuse ClickHouse cluster (covered by config/OTLP endpoint).

## Dependencies & Assumptions
- Depends on `chat-history-and-sse-contract` merged on `main`.
- Uses already-installed `opentelemetry-api` and `langsmith`.

## Test Strategy
- `pytest tests/eval/test_eval_and_observability.py` + `python scripts/run_eval_gate.py`.

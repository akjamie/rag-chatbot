# Technical Design: Six-Layer Eval & OTel-First Pluggable Observability

## Architecture & Component Interaction
```mermaid
flowchart LR
    QH["QueryHandler"] -->|"RAGTracer.span('route'|'retrieve'|'generate')"| OTel["observability/otel_tracer.py"]
    OTel -->|"providers=[langfuse|langsmith|both|none]"| Exporters["OTLP / Langfuse / LangSmith"]
    Eval["eval/six_layer_eval.py"] -->|"reads"| Golden["eval/golden_set.json"]
    Eval -->|"compares"| Baseline["eval/baseline.json"]
    CI[".github/workflows/ci.yml"] -->|"runs"| Gate["scripts/run_eval_gate.py (>2% blocks)"]
```

## Interface Contracts & Schemas
- `RAGTracer(providers: List[str], service_name: str = "rag-chatbot")`: context-manager `trace_span(name, attributes)` recording OTel GenAI conventions (`gen_ai.system`, `gen_ai.request.model`, `rag.retrieval.doc_ids`, `rag.latency_ms`).
- `SixLayerEvaluator.evaluate_all(records)` -> `{ "L0_parse": {...}, "L1_retrieval": {...}, "L2_generation": {...}, "L3_e2e": {...}, "L4_trajectory": {...}, "L5_online": {...} }`.
- `check_regression_gate(current, baseline, max_regression=0.02)` -> `(passed: bool, regressions: List[str])`.

## Security & Operational NFRs
- Tracer must never crash query execution if an exporter endpoint is unreachable.
- PII/secret keys are stripped from span attributes.

## Out of Scope
- LangGraph `StateGraph` migration (Phase 2).

## Test Strategy
- `tests/eval/test_eval_and_observability.py`

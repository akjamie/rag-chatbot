# Clarifications: establish-eval-and-observability

> Requirement: "Establish OTel-first pluggable observability (Langfuse/LangSmith) and a Six-Layer Evaluation Harness with CI regression gating (>2% regression blocks)."

## Settled decisions
- **Observability Provider Toggle**: Support `observability.providers: [langfuse | langsmith | both | none]` via `config/app.yaml` / env vars without changing application instrumentation code. Use `opentelemetry-api` GenAI semantic conventions (`gen_ai.system`, `gen_ai.request.model`, `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens`, `rag.retrieval.doc_ids`, `rag.latency_ms`).
- **Six-Layer Eval Harness**: Implement L0 (Parse), L1 (Retrieval: `recall@k`, `MRR@10`, `nDCG@10`), L2 (Generation: `faithfulness`, `citation_coverage`), L3 (E2E: `factual_correctness`, `refusal_accuracy`), L4 (Trajectory: `simple_query_hops <= 2`), and L5 (Online Drift: `adoption_rate`, `p95_latency_ms`) in `eval/six_layer_eval.py`.
- **CI Regression Gate**: Compare current evaluation run against `eval/baseline.json`; fail with non-zero exit code if any core metric regresses by more than `2%` (`0.02`).

## Risks
- Offline/CI environments lack live LLM API keys; the eval harness must support deterministic offline scoring (and pluggable LLM-judge when keys are present).

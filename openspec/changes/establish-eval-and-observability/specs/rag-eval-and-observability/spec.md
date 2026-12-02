# Capability: Six-Layer Eval & OTel-First Observability

## Purpose
Provide vendor-neutral OpenTelemetry GenAI observability (pluggable to Langfuse or LangSmith via config) and a Six-Layer Evaluation Harness with an automated CI regression gate.

## ADDED Requirements

### Requirement: OTel-First Pluggable Observability
`RAGTracer` SHALL instrument query lifecycle spans (`route`, `retrieve`, `rerank`, `generate`, `grade`) using OpenTelemetry GenAI semantic conventions and select active exporters from `observability.providers` (`langfuse`, `langsmith`, `both`, `none`) without code changes.

#### Scenario: Switch observability providers via configuration without code changes
- **GIVEN** `observability.providers` configured as `["langfuse"]`, `["langsmith"]`, `["both"]`, or `["none"]`
- **WHEN** `RAGTracer` initializes and records a `retrieve` span
- **THEN** the configured exporter adapters are activated, GenAI/RAG attributes are attached safely, and unreachable exporters never fail the query path.

**Acceptance criteria**
- [ ] AC1: `RAGTracer` supports `langfuse`, `langsmith`, `both`, and `none` via config and records OTel GenAI span attributes without failing queries (test: tests/eval/test_eval_and_observability.py)

### Requirement: Six-Layer Evaluation Harness and CI Regression Gate
`SixLayerEvaluator` SHALL compute L0-L5 metrics (`table_fidelity`, `recall@k`, `mrr@10`, `faithfulness`, `citation_coverage`, `factual_correctness`, `refusal_accuracy`, `simple_query_hops`, `adoption_rate`) from golden samples, and `check_regression_gate` SHALL fail when any core metric drops by more than `2%` (`0.02`) against `eval/baseline.json`.

#### Scenario: Block release when retrieval or citation metric regresses > 2%
- **GIVEN** a baseline metrics snapshot and a candidate evaluation run where `recall_at_10` or `citation_coverage` drops by `> 0.02`
- **WHEN** `check_regression_gate` executes
- **THEN** it returns `passed=False` with the regressed metric details and `scripts/run_eval_gate.py` exits non-zero.

**Acceptance criteria**
- [ ] AC2: `SixLayerEvaluator` computes all 6 layers (L0-L5) on `eval/golden_set.json` (test: tests/eval/test_eval_and_observability.py)
- [ ] AC3: `check_regression_gate` and `scripts/run_eval_gate.py` pass on baseline and block regressions `> 2%` (test: tests/eval/test_eval_and_observability.py)

## Constraints & NFRs
- Offline deterministic execution: `tests/eval/test_eval_and_observability.py` and `scripts/run_eval_gate.py` SHALL run without external LLM API keys.

## Out of Scope
- LangGraph `StateGraph` migration (Phase 2).

## Test Strategy
Automated unit/integration tests in `tests/eval/test_eval_and_observability.py` and CLI execution of `scripts/run_eval_gate.py`.

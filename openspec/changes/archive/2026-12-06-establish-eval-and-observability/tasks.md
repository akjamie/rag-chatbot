# Tasks: establish-eval-and-observability

## 1. OTel-First Pluggable Observability
- [x] 1.1 [IMPL] Add `observability/otel_tracer.py` (`RAGTracer`) supporting `observability.providers: [langfuse|langsmith|both|none]` with PII/secret stripping and wire into `QueryHandler` & `CommonConfig` (AC1) verify: `pytest tests/eval/test_eval_and_observability.py -k otel`
  - evidence: `test_otel_tracer_pluggable_providers_and_sanitization` -> PASS

## 2. Six-Layer Eval Harness & CI Gate
- [x] 2.1 [IMPL] Implement `eval/six_layer_eval.py` (`SixLayerEvaluator`, `check_regression_gate`) and starter `eval/golden_set.json` + `eval/baseline.json` (AC2) verify: `pytest tests/eval/test_eval_and_observability.py -k six_layer`
  - evidence: `test_six_layer_evaluator_on_golden_set` -> PASS
- [x] 2.2 [IMPL] Add `scripts/run_eval_gate.py` and `.github/workflows/ci.yml` enforcing `<= 2%` regression gate (AC3) verify: `python scripts/run_eval_gate.py`
  - evidence: `test_regression_gate_passes_baseline_and_blocks_drop` -> PASS

## 3. Verification
- [x] 3.1 [TEST] Run `asdlc test establish-eval-and-observability` and `asdlc verify` (AC1, AC2, AC3) verify: `asdlc test establish-eval-and-observability`
  - evidence: all acceptance tests and `asdlc verify` gates pass

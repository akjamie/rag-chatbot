import json
import os
import subprocess
import sys

from eval.six_layer_eval import SixLayerEvaluator, check_regression_gate
from observability.otel_tracer import RAGTracer


ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_otel_tracer_pluggable_providers_and_sanitization():
    """AC1: RAGTracer supports langfuse/langsmith/both/none via config, strips secrets, and never fails queries."""
    for cfg_val, expected in [
        (["langfuse"], ["langfuse"]),
        (["langsmith"], ["langsmith"]),
        (["both"], ["langfuse", "langsmith"]),
        (["none"], []),
    ]:
        tracer = RAGTracer(providers=cfg_val)
        assert tracer.providers == expected
        with tracer.trace_span("retrieve", {"gen_ai.system": "qdrant", "api_key": "secret123", "rag.retrieval.doc_ids": ["d1"]}):
            pass
        assert len(tracer.recorded_spans) == 1
        attrs = tracer.recorded_spans[0]["attributes"]
        assert "api_key" not in attrs
        assert attrs["gen_ai.system"] == "qdrant"
        assert "rag.latency_ms" in attrs


def test_six_layer_evaluator_on_golden_set():
    """AC2: SixLayerEvaluator computes all 6 layers (L0-L5) on eval/golden_set.json."""
    golden_path = os.path.join(ROOT, "eval", "golden_set.json")
    with open(golden_path, "r", encoding="utf-8") as f:
        records = json.load(f)

    metrics = SixLayerEvaluator().evaluate_all(records)
    for layer in ["L0_parse", "L1_retrieval", "L2_generation", "L3_e2e", "L4_trajectory", "L5_online"]:
        assert layer in metrics

    assert metrics["L1_retrieval"]["recall_at_10"] == 1.0
    assert metrics["L2_generation"]["citation_coverage"] == 1.0
    assert metrics["L3_e2e"]["refusal_accuracy"] == 1.0
    assert metrics["L4_trajectory"]["simple_query_hops_ok"] == 1.0


def test_regression_gate_passes_baseline_and_blocks_drop():
    """AC3: check_regression_gate and scripts/run_eval_gate.py pass on baseline and block >2% regression."""
    golden_path = os.path.join(ROOT, "eval", "golden_set.json")
    baseline_path = os.path.join(ROOT, "eval", "baseline.json")
    with open(golden_path, "r", encoding="utf-8") as f:
        records = json.load(f)
    with open(baseline_path, "r", encoding="utf-8") as f:
        baseline = json.load(f)

    current = SixLayerEvaluator().evaluate_all(records)
    passed, regressions = check_regression_gate(current, baseline, max_regression=0.02)
    assert passed is True, f"Unexpected regressions: {regressions}"

    # Simulate > 2% drop in recall_at_10
    degraded = json.loads(json.dumps(current))
    degraded["L1_retrieval"]["recall_at_10"] = baseline["L1_retrieval"]["recall_at_10"] - 0.05
    passed_bad, regressions_bad = check_regression_gate(degraded, baseline, max_regression=0.02)
    assert passed_bad is False
    assert any("recall_at_10" in msg for msg in regressions_bad)

    # Execute CLI script
    proc = subprocess.run(
        [sys.executable, os.path.join(ROOT, "scripts", "run_eval_gate.py"), "--max-regression", "0.02"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_otel_exporters_invoke_langsmith_and_langfuse_otlp(monkeypatch):
    """Verify LangSmith Client.create_run and Langfuse OTLP HTTP export are actually invoked."""
    from unittest.mock import MagicMock

    monkeypatch.setenv("LANGSMITH_API_KEY", "ls-test-key")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-test")
    monkeypatch.setenv("LANGFUSE_HOST", "http://localhost:3000")
    monkeypatch.setenv("LANGFUSE_SYNC_EXPORT", "1")

    mock_client = MagicMock()
    mock_urlopen = MagicMock()
    mock_urlopen.return_value.__enter__ = MagicMock(return_value=None)
    mock_urlopen.return_value.__exit__ = MagicMock(return_value=False)

    import langsmith
    import urllib.request

    monkeypatch.setattr(langsmith, "Client", MagicMock(return_value=mock_client))
    monkeypatch.setattr(urllib.request, "urlopen", mock_urlopen)

    tracer = RAGTracer(providers=["both"])
    with tracer.trace_span("retrieve", {"gen_ai.system": "qdrant", "secret_key": "dropme"}) as span:
        span.set_attribute("rag.retrieval.doc_ids", ["doc-1", "doc-2"])

    assert mock_client.create_run.called
    ls_kwargs = mock_client.create_run.call_args.kwargs
    assert ls_kwargs["run_type"] == "retriever"
    assert ls_kwargs["inputs"]["attributes"]["rag.retrieval.doc_ids"] == ["doc-1", "doc-2"]
    assert "secret_key" not in ls_kwargs["inputs"]["attributes"]

    assert mock_urlopen.called
    req = mock_urlopen.call_args.args[0]
    assert req.full_url == "http://localhost:3000/api/public/otel/v1/traces"
    assert req.get_header("Authorization").startswith("Basic ")
    body = json.loads(req.data.decode("utf-8"))
    span_data = body["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
    assert span_data["name"] == "retrieve"


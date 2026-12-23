import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from eval.six_layer_eval import SixLayerEvaluator, check_regression_gate


def _merge_predictions(golden_records, predictions):
    """Merge live pipeline outputs keyed by record 'id' into golden metadata."""
    by_id = {p["id"]: p for p in predictions if "id" in p}
    merged = []
    for g in golden_records:
        row = dict(g)
        pred = by_id.get(g.get("id"))
        if pred:
            for key in (
                "retrieved_doc_ids",
                "retrieved_contexts",
                "answer",
                "citations",
                "refusal",
                "hops",
                "tool_correct",
                "latency_ms",
            ):
                if key in pred:
                    row[key] = pred[key]
        merged.append(row)
    return merged


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Six-Layer Eval CI regression gate.")
    parser.add_argument("--golden", default=os.path.join(ROOT, "eval", "golden_set.json"))
    parser.add_argument("--predictions", default=None, help="Optional live pipeline output JSON file keyed by id.")
    parser.add_argument("--baseline", default=os.path.join(ROOT, "eval", "baseline.json"))
    parser.add_argument("--max-regression", type=float, default=0.02)
    args = parser.parse_args()

    with open(args.golden, "r", encoding="utf-8") as f:
        records = json.load(f)
    if args.predictions:
        with open(args.predictions, "r", encoding="utf-8") as f:
            records = _merge_predictions(records, json.load(f))
    with open(args.baseline, "r", encoding="utf-8") as f:
        baseline = json.load(f)

    evaluator = SixLayerEvaluator()
    current = evaluator.evaluate_all(records)
    passed, regressions = check_regression_gate(current, baseline, max_regression=args.max_regression)

    print(json.dumps({"current": current, "passed": passed, "regressions": regressions}, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

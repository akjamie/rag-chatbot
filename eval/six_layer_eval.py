import math
import re
from typing import Any, Dict, List, Tuple


def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9_]+", (text or "").lower()))


class SixLayerEvaluator:
    """Deterministic Six-Layer RAG Evaluator (L0 Parse -> L5 Online Drift)."""

    def evaluate_all(self, records: List[Dict[str, Any]]) -> Dict[str, Dict[str, float]]:
        if not records:
            return {
                "L0_parse": {"table_fidelity": 0.0, "non_empty_chunk_ratio": 0.0},
                "L1_retrieval": {"recall_at_10": 0.0, "mrr_at_10": 0.0, "ndcg_at_10": 0.0},
                "L2_generation": {"faithfulness": 0.0, "citation_coverage": 0.0},
                "L3_e2e": {"factual_correctness": 0.0, "refusal_accuracy": 0.0},
                "L4_trajectory": {"avg_hops": 0.0, "simple_query_hops_ok": 0.0, "tool_accuracy": 0.0},
                "L5_online": {"adoption_rate": 0.0, "p95_latency_ms": 0.0},
            }

        n = len(records)

        # L0 Parse
        table_scores = [float(r.get("table_fidelity", 1.0)) for r in records]
        non_empty = [1.0 if r.get("retrieved_contexts") or r.get("should_refuse") else 0.0 for r in records]

        # L1 Retrieval
        recalls, mrrs, ndcgs = [], [], []
        for r in records:
            expected = set(r.get("expected_doc_ids", []))
            retrieved = list(r.get("retrieved_doc_ids", []))[:10]
            if not expected:
                recalls.append(1.0)
                mrrs.append(1.0)
                ndcgs.append(1.0)
                continue
            hits = [1 if d in expected else 0 for d in retrieved]
            recalls.append(len(expected.intersection(retrieved)) / len(expected))
            rr = 0.0
            for idx, h in enumerate(hits, 1):
                if h:
                    rr = 1.0 / idx
                    break
            mrrs.append(rr)
            dcg = sum(h / math.log2(idx + 1) for idx, h in enumerate(hits, 1))
            ideal_hits = [1] * min(len(expected), 10)
            idcg = sum(h / math.log2(idx + 1) for idx, h in enumerate(ideal_hits, 1))
            ndcgs.append(dcg / idcg if idcg > 0 else 0.0)

        # L2 Generation
        faithfulness_scores, citation_cov_scores = [], []
        for r in records:
            ans_tokens = _tokenize(r.get("answer", ""))
            ctx_tokens = _tokenize(" ".join(r.get("retrieved_contexts", [])))
            if r.get("should_refuse"):
                faithfulness_scores.append(1.0 if r.get("refusal") else 0.0)
                citation_cov_scores.append(1.0)
                continue
            if ans_tokens and ctx_tokens:
                faithfulness_scores.append(len(ans_tokens.intersection(ctx_tokens)) / len(ans_tokens))
            else:
                faithfulness_scores.append(0.0)
            citation_cov_scores.append(1.0 if r.get("citations") else 0.0)

        # L3 E2E
        correctness_scores, refusal_scores = [], []
        for r in records:
            if r.get("should_refuse"):
                is_correct_refusal = 1.0 if r.get("refusal") else 0.0
                refusal_scores.append(is_correct_refusal)
                correctness_scores.append(is_correct_refusal)
            else:
                refusal_scores.append(1.0 if not r.get("refusal") else 0.0)
                expected_kw = _tokenize(r.get("expected_answer", ""))
                ans_kw = _tokenize(r.get("answer", ""))
                if expected_kw:
                    correctness_scores.append(len(expected_kw.intersection(ans_kw)) / len(expected_kw))
                else:
                    correctness_scores.append(1.0 if ans_kw else 0.0)

        # L4 Agent Trajectory
        hops = [float(r.get("hops", 1)) for r in records]
        simple_recs = [r for r in records if r.get("complexity", "simple") == "simple"]
        simple_ok = (
            sum(1.0 for r in simple_recs if r.get("hops", 1) <= 2) / len(simple_recs)
            if simple_recs
            else 1.0
        )
        tool_accs = [float(r.get("tool_correct", 1.0)) for r in records]

        # L5 Online
        liked_vals = [1.0 if r.get("liked") is True else 0.0 for r in records if r.get("liked") is not None]
        adoption = sum(liked_vals) / len(liked_vals) if liked_vals else 1.0
        latencies = sorted(float(r.get("latency_ms", 500.0)) for r in records)
        p95_idx = min(len(latencies) - 1, max(0, int(math.ceil(0.95 * len(latencies))) - 1))

        return {
            "L0_parse": {
                "table_fidelity": round(sum(table_scores) / n, 4),
                "non_empty_chunk_ratio": round(sum(non_empty) / n, 4),
            },
            "L1_retrieval": {
                "recall_at_10": round(sum(recalls) / n, 4),
                "mrr_at_10": round(sum(mrrs) / n, 4),
                "ndcg_at_10": round(sum(ndcgs) / n, 4),
            },
            "L2_generation": {
                "faithfulness": round(sum(faithfulness_scores) / n, 4),
                "citation_coverage": round(sum(citation_cov_scores) / n, 4),
            },
            "L3_e2e": {
                "factual_correctness": round(sum(correctness_scores) / n, 4),
                "refusal_accuracy": round(sum(refusal_scores) / n, 4),
            },
            "L4_trajectory": {
                "avg_hops": round(sum(hops) / n, 4),
                "simple_query_hops_ok": round(simple_ok, 4),
                "tool_accuracy": round(sum(tool_accs) / n, 4),
            },
            "L5_online": {
                "adoption_rate": round(adoption, 4),
                "p95_latency_ms": round(latencies[p95_idx], 2),
            },
        }


_GATED_METRICS = [
    ("L1_retrieval", "recall_at_10"),
    ("L1_retrieval", "mrr_at_10"),
    ("L2_generation", "faithfulness"),
    ("L2_generation", "citation_coverage"),
    ("L3_e2e", "factual_correctness"),
    ("L3_e2e", "refusal_accuracy"),
]


def check_regression_gate(
    current: Dict[str, Dict[str, float]],
    baseline: Dict[str, Dict[str, float]],
    max_regression: float = 0.02,
) -> Tuple[bool, List[str]]:
    """Return (passed, regression_messages) blocking drops > max_regression."""
    regressions: List[str] = []
    for layer, metric in _GATED_METRICS:
        cur_val = float(current.get(layer, {}).get(metric, 0.0))
        base_val = float(baseline.get(layer, {}).get(metric, 0.0))
        drop = base_val - cur_val
        if drop > max_regression + 1e-9:
            regressions.append(
                f"{layer}.{metric} regressed by {drop:.4f} (baseline={base_val:.4f}, current={cur_val:.4f}, limit={max_regression:.4f})"
            )
    return len(regressions) == 0, regressions

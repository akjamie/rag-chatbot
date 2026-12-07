"""Runnable offline benchmark comparing Regex, BGE-M3 cosine prototype, and Laya System 1 greeting pre-filter."""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
import time
from typing import Dict, List, Tuple

EVAL_DATASET_PATH = Path(__file__).resolve().parent / "data" / "greeting_router_eval.jsonl"
_GREET_RE = re.compile(
    r"^(hi|hello|hey|hey there|good morning|good afternoon|good evening|how are you|bye|goodbye|"
    r"thanks|thank you|你好|您好|早上好|下午好|晚上好|谢谢|再见|拜拜)[\s!?.。！，]*$",
    re.I,
)


def load_eval_dataset(path: Path = EVAL_DATASET_PATH) -> List[Dict[str, str]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _metrics(preds: List[Tuple[str, bool, float]]) -> Dict[str, float]:
    tp = sum(1 for gold, pred, _ in preds if gold == "GREETING" and pred)
    fp = sum(1 for gold, pred, _ in preds if gold == "DOMAIN_QUERY" and pred)
    fn = sum(1 for gold, pred, _ in preds if gold == "GREETING" and not pred)
    precision = tp / (tp + fp) if (tp + fp) else 1.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    lats = sorted(ms for _, _, ms in preds)
    p50 = lats[len(lats) // 2] if lats else 0.0
    p95 = lats[min(len(lats) - 1, int(len(lats) * 0.95))] if lats else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "p50_ms": round(p50, 2),
        "p95_ms": round(p95, 2),
    }


def main() -> None:
    from langchain_huggingface import HuggingFaceEmbeddings
    from utils.laya_router import LayaSystem1Router

    rows = load_eval_dataset()
    print(f"Loaded {len(rows)} eval samples from {EVAL_DATASET_PATH}")

    # 1. Regex baseline
    rx_preds = []
    for row in rows:
        t0 = time.perf_counter()
        pred = bool(_GREET_RE.match(row["text"].strip()))
        rx_preds.append((row["label"], pred, (time.perf_counter() - t0) * 1000))
    print("REGEX:", _metrics(rx_preds))

    # 2. BGE-M3 cosine prototype baseline
    emb = HuggingFaceEmbeddings(model_name="BAAI/bge-m3")
    g_proto = emb.embed_query("hi hello good morning how are you bye thank you 你好 早上好 谢谢 再见")
    d_proto = emb.embed_query("technical RAG database configuration code architecture question query")

    def _cos(a, b):
        return sum(x * y for x, y in zip(a, b)) / (
            math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(x * x for x in b))
        )

    bge_preds = []
    for row in rows:
        t0 = time.perf_counter()
        vec = emb.embed_query(row["text"])
        pred = (_cos(vec, g_proto) - _cos(vec, d_proto)) > 0.08
        bge_preds.append((row["label"], pred, (time.perf_counter() - t0) * 1000))
    print("BGE-M3:", _metrics(bge_preds))

    # 3. Laya System 1 threshold sweep (with deterministic pre-guards)
    target_precision = 0.995
    laya_94_metrics = None
    for thresh in (0.90, 0.92, 0.94, 0.95):
        router = LayaSystem1Router(greeting_threshold=thresh, mode="active")
        router.ensure_ready()
        laya_preds = []
        for row in rows:
            t0 = time.perf_counter()
            res = router.classify(row["text"])
            laya_preds.append((row["label"], res is not None, (time.perf_counter() - t0) * 1000))
        m = _metrics(laya_preds)
        if thresh == 0.94:
            laya_94_metrics = m
        print(f"LAYA@{thresh:.2f}:", m, "metrics=", router.get_metrics())

    if "--gate" in __import__("sys").argv and laya_94_metrics and laya_94_metrics["precision"] < target_precision:
        raise SystemExit(
            f"Precision gate failed: {laya_94_metrics['precision']} < {target_precision}"
        )


if __name__ == "__main__":
    main()

"""Multi-hop golden-set regression guard benchmark: vector_only vs graph_hybrid (LightRAGPilot RRF)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from langchain_core.documents import Document

from handler.tools.lightrag_pilot import LightRAGPilot, filter_authorized_docs, rrf_fuse

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> set[str]:
    return set(_TOKEN_RE.findall((text or "").lower()))


def _vector_only_retrieve(
    query: str,
    corpus_docs: List[Document],
    top_k: int = 5,
    user_context: Optional[Dict[str, Any]] = None,
) -> List[Document]:
    q_tokens = _tokens(query)
    scored: List[Tuple[float, Document]] = []
    for doc in filter_authorized_docs(corpus_docs, user_context=user_context):
        d_tokens = _tokens(doc.page_content)
        overlap = len(q_tokens & d_tokens)
        if overlap > 0:
            scored.append((overlap / max(1, len(q_tokens)), doc))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [doc for _score, doc in scored[: max(1, int(top_k))]]


def _score_metrics(queries: List[Dict[str, Any]], retrieved_per_query: List[List[Document]], top_k: int) -> Dict[str, float]:
    recalls: List[float] = []
    mrrs: List[float] = []
    for item, docs in zip(queries, retrieved_per_query):
        expected = set(item.get("expected_doc_ids") or [])
        if not expected:
            continue
        got_ids = [str((d.metadata or {}).get("doc_id", "")) for d in docs[:top_k]]
        hits = len(expected & set(got_ids))
        recalls.append(hits / len(expected))
        rr = 0.0
        for rank, doc_id in enumerate(got_ids, start=1):
            if doc_id in expected:
                rr = 1.0 / rank
                break
        mrrs.append(rr)
    n = max(1, len(recalls))
    return {
        "recall_at_k": round(sum(recalls) / n, 4),
        "mrr": round(sum(mrrs) / n, 4),
    }


def run_graph_vs_vector_benchmark(
    golden_path: Optional[str] = None,
    top_k: int = 5,
    k_rrf: int = 60,
) -> Dict[str, Any]:
    """Run deterministic regression guard comparing vector_only vs graph_hybrid on multihop_golden_set.json."""
    path = Path(golden_path) if golden_path else Path(__file__).with_name("multihop_golden_set.json")
    payload = json.loads(path.read_text(encoding="utf-8"))

    corpus_docs = [
        Document(
            page_content=entry["page_content"],
            metadata={k: v for k, v in entry.items() if k != "page_content"},
        )
        for entry in payload["corpus"]
    ]
    relations = [tuple(rel) for rel in payload.get("relations", [])]
    queries = payload["queries"]
    user_context = {"acl_groups": ["public"]}

    pilot = LightRAGPilot.from_documents(corpus_docs, relations=relations, k_rrf=k_rrf)

    vec_results: List[List[Document]] = []
    hybrid_results: List[List[Document]] = []
    for item in queries:
        q = item["query"]
        vec_docs = _vector_only_retrieve(q, corpus_docs, top_k=top_k, user_context=user_context)
        graph_docs = pilot.retrieve(q, mode="dual", top_k=top_k, user_context=user_context)
        fused = rrf_fuse([vec_docs, graph_docs], k_rrf=k_rrf, top_k=top_k)
        vec_results.append(vec_docs)
        hybrid_results.append(fused)

    vec_metrics = _score_metrics(queries, vec_results, top_k=top_k)
    hybrid_metrics = _score_metrics(queries, hybrid_results, top_k=top_k)
    passed = (
        hybrid_metrics["recall_at_k"] > vec_metrics["recall_at_k"]
        and hybrid_metrics["mrr"] > vec_metrics["mrr"]
    )
    return {
        "mode": "regression_guard",
        "baseline_type": "lexical_proxy",
        "note": "Deterministic offline regression fixture using lexical baseline proxy (not live BGE-M3/Qdrant).",
        "top_k": top_k,
        "k_rrf": k_rrf,
        "vector_only": vec_metrics,
        "graph_hybrid": hybrid_metrics,
        "passed": passed,
    }

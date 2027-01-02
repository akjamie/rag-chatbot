"""Adaptive-RAG complexity router and zero-LLM CRAG retrieval evaluator."""

from __future__ import annotations

import re
from typing import Any, List, Literal

RouteType = Literal["direct", "fast", "agentic"]
CRAGVerdict = Literal["correct", "ambiguous", "incorrect"]

_GREETING_RE = re.compile(
    r"^\s*(hi|hello|hey|good\s+(morning|afternoon|evening)|thanks|thank\s+you|bye|how\s+are\s+you)[!?. ]*$",
    re.IGNORECASE,
)

_AGENTIC_KEYWORDS = (
    "compare",
    "contrast",
    "difference between",
    "relationship",
    "impact of",
    "how does",
    "why did",
    "multi-hop",
    "across",
    "step by step",
    "end-to-end",
)


def classify_query_route(query: str, override_mode: str | None = None) -> RouteType:
    """Classify query complexity into 'direct', 'fast', or 'agentic' without an LLM call."""
    if override_mode in ("direct", "fast", "agentic"):
        return override_mode  # type: ignore[return-value]

    text = (query or "").strip()
    if not text or _GREETING_RE.match(text):
        return "direct"

    low = text.lower()
    if any(kw in low for kw in _AGENTIC_KEYWORDS) or text.count("?") > 1 or len(text.split()) >= 22:
        return "agentic"

    return "fast"


def evaluate_retrieval_crag(
    documents: List[Any],
    high_threshold: float = 0.7,
    low_threshold: float = 0.4,
) -> CRAGVerdict:
    """Zero-LLM CRAG evaluator using top relevance/vector score."""
    if not documents:
        return "incorrect"

    top_score = 0.0
    for doc in documents:
        meta = getattr(doc, "metadata", None) if not isinstance(doc, dict) else doc.get("metadata", {})
        meta = meta or {}
        score = float(meta.get("relevance_score", meta.get("vector_score", 0.0)) or 0.0)
        if score > top_score:
            top_score = score

    if top_score >= high_threshold:
        return "correct"
    if top_score >= low_threshold:
        return "ambiguous"
    return "incorrect"


import re as _re

_KB_SOP_INTENT_RE = _re.compile(
    r"(SOP|规范|流程|制度|policy|knowledge\s+base|内部文档)",
    _re.IGNORECASE,
)


def resolve_attachment_route(
    *,
    user_input: str,
    request_attachment_ids: list[str] | None = None,
    active_session_attachments: list[dict] | None = None,
) -> dict:
    """Gate queries into legacy, direct_multimodal, or hybrid KB+attachment routing."""
    req_ids = [str(i) for i in (request_attachment_ids or []) if i]
    active_list = list(active_session_attachments or [])
    active_ids = [str(item.get("attachment_id")) for item in active_list if item.get("attachment_id")]

    resolved_ids = list(dict.fromkeys([*req_ids, *active_ids]))
    if not resolved_ids:
        return {"mode": "legacy", "skip_kb": False, "resolved_ids": [], "retrieval_query": user_input}

    if _KB_SOP_INTENT_RE.search(user_input or ""):
        summaries = [
            f"{item.get('filename', '')} ({item.get('toc_summary', '')})".strip()
            for item in active_list
            if item.get("filename")
        ]
        suffix = f" [Attachments: {'; '.join(summaries)}]" if summaries else ""
        return {
            "mode": "hybrid",
            "skip_kb": False,
            "resolved_ids": resolved_ids,
            "retrieval_query": f"{user_input}{suffix}",
        }

    return {
        "mode": "direct_multimodal",
        "skip_kb": True,
        "resolved_ids": resolved_ids,
        "retrieval_query": user_input,
    }

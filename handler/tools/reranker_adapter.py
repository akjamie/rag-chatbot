"""Unified RerankerAdapter normalizing CrossEncoder, Qwen3-Reranker, Jina, and FlagReranker."""

from __future__ import annotations

from typing import Any, List


class RerankerAdapter:
    """Normalizes reranker backends to compute_score(query, passages) -> List[float]."""

    def __init__(self, backend: Any):
        self.backend = backend

    def compute_score(self, query: str, passages: List[str]) -> List[float]:
        if not passages:
            return []

        pairs = [(query, passage) for passage in passages]
        if hasattr(self.backend, "predict"):
            raw_scores = self.backend.predict(pairs)
        elif hasattr(self.backend, "compute_score"):
            try:
                raw_scores = self.backend.compute_score(pairs)
            except TypeError:
                raw_scores = self.backend.compute_score(query, passages)
        elif callable(self.backend):
            raw_scores = self.backend(query, passages)
        else:
            raise TypeError(
                f"Unsupported reranker backend: {type(self.backend).__name__}"
            )

        if hasattr(raw_scores, "tolist"):
            raw_scores = raw_scores.tolist()
        if isinstance(raw_scores, (int, float)):
            return [float(raw_scores)]
        return [float(s) for s in raw_scores]

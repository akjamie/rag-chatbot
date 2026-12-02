"""Unified RerankerAdapter normalizing CrossEncoder, Qwen3-Reranker CausalLM, Jina, and FlagReranker."""

from __future__ import annotations

import math
from typing import Any, List, Optional


class Qwen3CausalLMReranker:
    """CausalLM yes/no logit scorer for Qwen3-Reranker-0.6B/4B/8B."""

    _SYSTEM = (
        "Judge whether the Document meets the requirements based on the Query and the Instruct provided. "
        'Note that the answer can only be "yes" or "no".'
    )
    _DEFAULT_INSTRUCT = "Given a web search query, retrieve relevant passages that answer the query"

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-Reranker-0.6B",
        model: Optional[Any] = None,
        tokenizer: Optional[Any] = None,
        max_length: int = 4096,
    ):
        self.model_name = model_name
        self._model = model
        self._tokenizer = tokenizer
        self.max_length = max_length

    def _ensure_loaded(self) -> None:
        if self._model is None or self._tokenizer is None:
            from transformers import AutoModelForCausalLM, AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name, padding_side="left")
            self._model = AutoModelForCausalLM.from_pretrained(self.model_name).eval()

    def _format_prompt(self, query: str, passage: str) -> str:
        return (
            f"<|im_start|>system\n{self._SYSTEM}<|im_end|>\n"
            f"<|im_start|>user\n<Instruct>: {self._DEFAULT_INSTRUCT}\n"
            f"<Query>: {query}\n<Document>: {passage}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )

    def compute_score(self, query: str, passages: List[str]) -> List[float]:
        if not passages:
            return []
        self._ensure_loaded()
        import torch

        yes_id = self._tokenizer.convert_tokens_to_ids("yes")
        no_id = self._tokenizer.convert_tokens_to_ids("no")
        prompts = [self._format_prompt(query, p) for p in passages]
        inputs = self._tokenizer(
            prompts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        with torch.no_grad():
            logits = self._model(**inputs).logits[:, -1, :]

        scores: List[float] = []
        for row in logits:
            yes_logit = float(row[yes_id])
            no_logit = float(row[no_id])
            max_l = max(yes_logit, no_logit)
            exp_yes = math.exp(yes_logit - max_l)
            exp_no = math.exp(no_logit - max_l)
            scores.append(exp_yes / (exp_yes + exp_no))
        return scores


class RerankerAdapter:
    """Normalizes reranker backends to compute_score(query, passages) -> List[float]."""

    def __init__(self, backend: Any):
        self.backend = backend

    def compute_score(self, query: str, passages: List[str]) -> List[float]:
        if not passages:
            return []

        if isinstance(self.backend, Qwen3CausalLMReranker):
            return self.backend.compute_score(query, passages)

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

"""In-process Laya System 1 decision/routing engine with confidence gating and graceful System 2 fallback."""

from dataclasses import dataclass
from typing import Any, Optional

from utils.logging_util import logger

ROUTE_QUESTIONS = {
    "route": {
        "type": "choice",
        "instructions": (
            "Classify whether the user message is ONLY a simple conversational greeting "
            "or a domain/knowledge question requiring search or reasoning."
        ),
        "criteria": {
            "GREETING": "Simple greeting or salutation such as hi, hello, hey, good morning, how are you, or 你好.",
            "DOMAIN_QUERY": "Any knowledge question, technical query, document request, or task.",
        },
    }
}


@dataclass(frozen=True)
class LayaRouteResult:
    route: str
    confidence: float
    model: str = "laya-system1"


class LayaSystem1Router:
    """In-process Laya System 1 router with confidence gating and graceful fallback."""

    def __init__(
        self,
        model: str = "convaiinnovations/laya",
        confidence_threshold: float = 0.65,
        preload: bool = False,
        router_instance: Optional[Any] = None,
    ):
        self.model = model or "convaiinnovations/laya"
        self.confidence_threshold = float(confidence_threshold)
        self.preload = bool(preload)
        self._router = router_instance
        if self._router is None and self.preload:
            self._ensure_router()

    def _ensure_router(self) -> Any:
        if self._router is None:
            from laya import Router

            kwargs = {"preload": True}
            if self.model and self.model != "convaiinnovations/laya":
                kwargs["models"] = {"multilingual": self.model}
            self._router = Router(**kwargs)
        return self._router

    def classify(self, user_input: str) -> Optional[LayaRouteResult]:
        """Classify user_input via in-process Laya System 1; return None on low confidence or error."""
        try:
            router = self._ensure_router()
            pred = router.predict({"message": user_input}, ROUTE_QUESTIONS)
            answers = pred.get("answers", pred) if isinstance(pred, dict) else {}
            route_info = answers.get("route", {}) if isinstance(answers, dict) else {}
            choice = str(route_info.get("choice") or route_info.get("label") or "").strip().upper()
            if choice not in ("GREETING", "DOMAIN_QUERY"):
                return None
            probs = route_info.get("probabilities") or {}
            confidence = float(
                route_info.get("confidence")
                or (probs.get(choice) if isinstance(probs, dict) else 0.0)
                or 0.0
            )
            if confidence < self.confidence_threshold:
                logger.info(
                    f"Laya System 1 confidence {confidence:.2f} < {self.confidence_threshold:.2f}; escalating to System 2"
                )
                return None
            return LayaRouteResult(route=choice, confidence=confidence, model="laya-system1")
        except Exception as exc:
            logger.warning(f"Laya System 1 unavailable ({exc}); falling back to System 2")
            return None

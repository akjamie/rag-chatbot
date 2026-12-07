"""In-process Laya System 1 greeting pre-filter with singleton caching, circuit breaker, and shadow mode."""

from dataclasses import dataclass
import threading
import time
from typing import Any, Dict, Optional, Tuple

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
    """In-process Laya System 1 pre-filter with asymmetric greeting-only gating, circuit breaker, and shadow mode."""

    def __init__(
        self,
        model: str = "convaiinnovations/laya",
        revision: Optional[str] = "ed6524f5ce8961e6b8dbd25004fa9b8ac8e80ec5",
        greeting_threshold: float = 0.94,
        mode: str = "active",
        preload: bool = False,
        max_consecutive_failures: int = 3,
        cooldown_seconds: float = 60.0,
        router_instance: Optional[Any] = None,
    ):
        self.model = model or "convaiinnovations/laya"
        self.revision = revision
        self.greeting_threshold = float(greeting_threshold)
        self.mode = (mode or "active").lower()
        self.preload = bool(preload)
        self.max_consecutive_failures = int(max_consecutive_failures)
        self.cooldown_seconds = float(cooldown_seconds)
        self._router = router_instance
        self._lock = threading.Lock()
        self._consecutive_failures = 0
        self._circuit_open_until = 0.0
        self._metrics: Dict[str, int] = {
            "calls": 0,
            "greeting_hits": 0,
            "escalations": 0,
            "shadow_predictions": 0,
            "errors": 0,
            "circuit_open_skips": 0,
        }
        if self._router is None and self.preload:
            self._ensure_router()

    def _ensure_router(self) -> Any:
        if self._router is None:
            with self._lock:
                if self._router is None:
                    from laya import Router

                    kwargs: Dict[str, Any] = {"preload": True}
                    if self.revision:
                        kwargs["revision"] = self.revision
                    if self.model and self.model != "convaiinnovations/laya":
                        kwargs["models"] = {"multilingual": self.model}
                    self._router = Router(**kwargs)
        return self._router

    def get_metrics(self) -> Dict[str, Any]:
        with self._lock:
            snap = dict(self._metrics)
            snap["circuit_open"] = time.monotonic() < self._circuit_open_until
            return snap

    def classify(self, user_input: str) -> Optional[LayaRouteResult]:
        """Short-circuit high-confidence GREETINGs only; return None to escalate or in shadow/open-circuit mode."""
        now = time.monotonic()
        with self._lock:
            self._metrics["calls"] += 1
            if now < self._circuit_open_until:
                self._metrics["circuit_open_skips"] += 1
                return None

        try:
            router = self._ensure_router()
            pred = router.predict({"message": user_input}, ROUTE_QUESTIONS)
            with self._lock:
                self._consecutive_failures = 0

            answers = pred.get("answers", pred) if isinstance(pred, dict) else {}
            route_info = answers.get("route", {}) if isinstance(answers, dict) else {}
            choice = str(route_info.get("choice") or route_info.get("label") or "").strip().upper()
            probs = route_info.get("probabilities") or {}
            confidence = float(
                route_info.get("confidence")
                or (probs.get(choice) if isinstance(probs, dict) else 0.0)
                or 0.0
            )

            if self.mode == "shadow":
                with self._lock:
                    self._metrics["shadow_predictions"] += 1
                logger.info(
                    f"[SHADOW] Laya System 1 predicted choice={choice or 'NONE'} (confidence={confidence:.4f}); "
                    "continuing with System 2"
                )
                return None

            # Asymmetric error-cost gate: ONLY short-circuit high-confidence GREETINGs.
            # Domain queries or uncertain inputs always escalate to System 2 so retrieval is never skipped.
            if choice == "GREETING" and confidence >= self.greeting_threshold:
                with self._lock:
                    self._metrics["greeting_hits"] += 1
                return LayaRouteResult(route="GREETING", confidence=confidence, model="laya-system1")

            with self._lock:
                self._metrics["escalations"] += 1
            logger.info(
                f"Laya System 1 escalating to System 2 (choice={choice or 'NONE'}, confidence={confidence:.4f}, "
                f"greeting_threshold={self.greeting_threshold:.2f})"
            )
            return None
        except Exception as exc:
            with self._lock:
                self._metrics["errors"] += 1
                self._consecutive_failures += 1
                if self._consecutive_failures >= self.max_consecutive_failures:
                    self._circuit_open_until = time.monotonic() + self.cooldown_seconds
                    logger.error(
                        f"Laya System 1 circuit breaker opened for {self.cooldown_seconds:.0f}s "
                        f"after {self._consecutive_failures} consecutive errors: {exc}"
                    )
                else:
                    logger.warning(f"Laya System 1 unavailable ({exc}); falling back to System 2")
            return None


_SHARED_ROUTERS: Dict[Tuple[str, Optional[str], float, str], LayaSystem1Router] = {}
_SHARED_LOCK = threading.Lock()


def get_shared_laya_router(
    model: str = "convaiinnovations/laya",
    revision: Optional[str] = "ed6524f5ce8961e6b8dbd25004fa9b8ac8e80ec5",
    greeting_threshold: float = 0.94,
    mode: str = "active",
    preload: bool = False,
) -> LayaSystem1Router:
    """Return a process-wide singleton LayaSystem1Router so weights are never reloaded per HTTP request."""
    key = (model or "convaiinnovations/laya", revision, float(greeting_threshold), (mode or "active").lower())
    with _SHARED_LOCK:
        router = _SHARED_ROUTERS.get(key)
        if router is None:
            router = LayaSystem1Router(
                model=key[0],
                revision=key[1],
                greeting_threshold=key[2],
                mode=key[3],
                preload=preload,
            )
            _SHARED_ROUTERS[key] = router
        return router

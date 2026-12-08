"""In-process Laya System 1 greeting pre-filter with singleton caching, circuit breaker, and shadow mode."""

from dataclasses import dataclass
import re
import threading
import time
from typing import Any, Dict, Optional, Tuple

from utils.logging_util import logger

DEFAULT_LAYA_REVISION = "ed6524f5ce8961e6b8dbd25004fa9b8ac8e80ec5"
VALID_MODES = ("active", "shadow")
_PREGUARD_BLOCK_RE = re.compile(r"([?？\d]|https?://|```)", re.IGNORECASE)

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


@dataclass(frozen=True)
class LayaShadowPrediction:
    choice: Optional[str]
    confidence: Optional[float]
    skipped_reason: Optional[str] = None


class LayaSystem1Router:
    """In-process Laya System 1 pre-filter with non-blocking warmup, asymmetric gating, breaker, and shadow mode."""

    def __init__(
        self,
        model: str = "convaiinnovations/laya",
        revision: Optional[str] = DEFAULT_LAYA_REVISION,
        greeting_threshold: float = 0.94,
        mode: str = "shadow",
        preload: bool = False,
        max_consecutive_failures: int = 3,
        cooldown_seconds: float = 60.0,
        max_concurrent_predict: int = 4,
        predict_budget_ms: float = 250.0,
        warmup_backoff_initial_s: float = 5.0,
        warmup_backoff_max_s: float = 300.0,
        router_instance: Optional[Any] = None,
    ):
        normalized_mode = (mode or "shadow").strip().lower()
        if normalized_mode not in VALID_MODES:
            raise ValueError(f"Unsupported router mode {mode!r}; expected one of {VALID_MODES}")

        self.model = model or "convaiinnovations/laya"
        self.revision = revision or DEFAULT_LAYA_REVISION
        self.greeting_threshold = float(greeting_threshold)
        self.mode = normalized_mode
        self.preload = bool(preload)
        self.max_consecutive_failures = int(max_consecutive_failures)
        self.cooldown_seconds = float(cooldown_seconds)
        self.predict_budget_ms = float(predict_budget_ms)
        self.warmup_backoff_initial_s = float(warmup_backoff_initial_s)
        self.warmup_backoff_max_s = float(warmup_backoff_max_s)

        self._router = router_instance
        self._ready = router_instance is not None
        self._warming = False

        # Separate load lock from metrics lock so cold-start loading never blocks metrics or fast escalations.
        self._load_lock = threading.Lock()
        self._warm_state_lock = threading.Lock()
        self._metrics_lock = threading.Lock()
        self._predict_sem = threading.Semaphore(max(1, int(max_concurrent_predict)))
        self._stop_warmup = threading.Event()

        self._consecutive_failures = 0
        self._circuit_open_until = 0.0
        self._metrics: Dict[str, int] = {
            "calls": 0,
            "greeting_hits": 0,
            "escalations": 0,
            "not_ready_skips": 0,
            "preguard_skips": 0,
            "shadow_predictions": 0,
            "load_errors": 0,
            "errors": 0,
            "circuit_open_skips": 0,
            "concurrency_skips": 0,
            "budget_overruns": 0,
        }
        if self._router is None and self.preload:
            self.ensure_ready()

    def is_ready(self) -> bool:
        return self._ready

    def ensure_ready(self) -> Any:
        """Load ONLY the multilingual checkpoint once per process under _load_lock."""
        if self._router is not None:
            self._ready = True
            return self._router
        with self._load_lock:
            if self._router is None:
                from laya import Router

                kwargs: Dict[str, Any] = {
                    "preload": False,
                    "default": "multilingual",
                    "revision": self.revision,
                }
                if self.model and self.model != "convaiinnovations/laya":
                    kwargs["models"] = {"multilingual": self.model}
                router = Router(**kwargs)
                router.load("multilingual")
                self._router = router
                self._ready = True
        return self._router

    def warmup_background(self) -> None:
        """Start idempotent background warmup with exponential backoff (never blocks request threads)."""
        with self._warm_state_lock:
            if self._ready or self._warming:
                return
            self._warming = True

        def _bg():
            delay = self.warmup_backoff_initial_s
            try:
                while not self._ready and not self._stop_warmup.is_set():
                    try:
                        self.ensure_ready()
                        return
                    except Exception as exc:
                        with self._metrics_lock:
                            self._metrics["load_errors"] += 1
                        logger.warning(
                            f"Laya System 1 background warmup failed ({exc}); retrying in {delay:.1f}s"
                        )
                        if self._stop_warmup.wait(delay):
                            return
                        delay = min(self.warmup_backoff_max_s, delay * 2.0)
            finally:
                with self._warm_state_lock:
                    self._warming = False

        threading.Thread(target=_bg, name="laya-warmup", daemon=True).start()

    @staticmethod
    def _passes_greeting_preguard(user_input: str) -> bool:
        text = (user_input or "").strip()
        if not text or len(text) > 40:
            return False
        if _PREGUARD_BLOCK_RE.search(text):
            return False
        return True

    def get_metrics(self) -> Dict[str, Any]:
        with self._metrics_lock:
            snap = dict(self._metrics)
            snap["ready"] = self._ready
            snap["warming"] = self._warming
            snap["circuit_open"] = time.monotonic() < self._circuit_open_until
            return snap

    def _record_predict_error(self, exc: Any) -> None:
        with self._metrics_lock:
            self._metrics["errors"] += 1
            self._consecutive_failures += 1
            if self._consecutive_failures >= self.max_consecutive_failures:
                self._circuit_open_until = time.monotonic() + self.cooldown_seconds
                logger.error(
                    f"Laya System 1 circuit breaker opened for {self.cooldown_seconds:.0f}s "
                    f"after {self._consecutive_failures} consecutive errors: {exc}"
                )
            else:
                logger.warning(f"Laya System 1 predict failed ({exc}); falling back to System 2")

    def _shadow_skip(self, reason: str) -> Tuple[None, Optional[LayaShadowPrediction]]:
        if self.mode == "shadow":
            return None, LayaShadowPrediction(choice=None, confidence=None, skipped_reason=reason)
        return None, None

    def classify_with_shadow(self, user_input: str) -> Tuple[Optional[LayaRouteResult], Optional[LayaShadowPrediction]]:
        """Run System 1 classification without ever loading models in the request path."""
        now = time.monotonic()
        with self._metrics_lock:
            self._metrics["calls"] += 1
            if now < self._circuit_open_until:
                self._metrics["circuit_open_skips"] += 1
                return self._shadow_skip("circuit_open")

        if not self._ready:
            with self._metrics_lock:
                self._metrics["not_ready_skips"] += 1
                self._metrics["escalations"] += 1
            self.warmup_background()
            return self._shadow_skip("not_ready")

        if not self._passes_greeting_preguard(user_input):
            with self._metrics_lock:
                self._metrics["preguard_skips"] += 1
                self._metrics["escalations"] += 1
            return self._shadow_skip("preguard")

        if not self._predict_sem.acquire(timeout=0.05):
            with self._metrics_lock:
                self._metrics["concurrency_skips"] += 1
                self._metrics["escalations"] += 1
            return self._shadow_skip("concurrency_limit")

        try:
            router = self._router
            if router is None:
                return self._shadow_skip("not_ready")
            t0 = time.perf_counter()
            pred = router.predict({"message": user_input}, ROUTE_QUESTIONS, model="multilingual")
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if elapsed_ms > self.predict_budget_ms:
                with self._metrics_lock:
                    self._metrics["budget_overruns"] += 1

            answers = pred.get("answers", pred) if isinstance(pred, dict) else None
            route_info = answers.get("route") if isinstance(answers, dict) else None
            if not isinstance(route_info, dict):
                raise ValueError("Missing 'route' payload in Laya prediction")

            choice = str(route_info.get("choice") or route_info.get("label") or "").strip().upper()
            if choice not in ("GREETING", "DOMAIN_QUERY"):
                raise ValueError(f"Invalid Laya choice {choice!r}")

            raw_conf = route_info.get("confidence")
            if raw_conf is None:
                probs = route_info.get("probabilities") or {}
                raw_conf = probs.get(choice) if isinstance(probs, dict) else None
            if raw_conf is None:
                raise ValueError("Missing confidence/probability in Laya prediction")

            confidence = float(raw_conf)
            if not (0.0 <= confidence <= 1.0):
                raise ValueError(f"Out-of-range confidence {confidence}")

            with self._metrics_lock:
                self._consecutive_failures = 0

            if self.mode == "shadow":
                with self._metrics_lock:
                    self._metrics["shadow_predictions"] += 1
                return None, LayaShadowPrediction(choice=choice, confidence=confidence, skipped_reason=None)

            if choice == "GREETING" and confidence >= self.greeting_threshold:
                with self._metrics_lock:
                    self._metrics["greeting_hits"] += 1
                return LayaRouteResult(route="GREETING", confidence=confidence, model="laya-system1"), None

            with self._metrics_lock:
                self._metrics["escalations"] += 1
            return None, None
        except Exception as exc:
            self._record_predict_error(exc)
            return self._shadow_skip("predict_error")
        finally:
            self._predict_sem.release()

    def classify(self, user_input: str) -> Optional[LayaRouteResult]:
        """Short-circuit high-confidence GREETINGs only; return None to escalate or in shadow/open-circuit mode."""
        active_res, _ = self.classify_with_shadow(user_input)
        return active_res


_SHARED_ROUTERS: Dict[Tuple[str, str, float, str], LayaSystem1Router] = {}
_SHARED_LOCK = threading.Lock()


def get_shared_laya_router(
    model: str = "convaiinnovations/laya",
    revision: Optional[str] = DEFAULT_LAYA_REVISION,
    greeting_threshold: float = 0.94,
    mode: str = "shadow",
    preload: bool = False,
) -> LayaSystem1Router:
    """Return a process-wide singleton LayaSystem1Router so weights are never reloaded per HTTP request."""
    norm_mode = (mode or "shadow").strip().lower()
    if norm_mode not in VALID_MODES:
        raise ValueError(f"Unsupported router mode {mode!r}; expected one of {VALID_MODES}")
    resolved_model = model or "convaiinnovations/laya"
    resolved_rev = revision or DEFAULT_LAYA_REVISION
    key = (resolved_model, resolved_rev, float(greeting_threshold), norm_mode)
    with _SHARED_LOCK:
        router = _SHARED_ROUTERS.get(key)
        if router is None:
            router = LayaSystem1Router(
                model=resolved_model,
                revision=resolved_rev,
                greeting_threshold=key[2],
                mode=norm_mode,
                preload=False,
            )
            _SHARED_ROUTERS[key] = router
    if preload and not router.is_ready():
        router.ensure_ready()
    return router


def get_all_router_metrics() -> Dict[str, Dict[str, Any]]:
    """Return metrics snapshots for all initialized shared Laya routers (for /health observability)."""
    with _SHARED_LOCK:
        items = list(_SHARED_ROUTERS.items())
    return {f"{k[0]}@{k[1][:8]}@{k[2]}@{k[3]}": r.get_metrics() for k, r in items}


def stop_all_warmups() -> None:
    """Signal all shared router background warmup threads to stop on app shutdown."""
    with _SHARED_LOCK:
        routers = list(_SHARED_ROUTERS.values())
    for r in routers:
        r._stop_warmup.set()

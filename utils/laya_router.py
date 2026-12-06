"""Client for Laya System 1 local routing sidecar with confidence gating and graceful fallback."""

from dataclasses import dataclass
from typing import Any, Optional

import httpx

from utils.logging_util import logger


@dataclass(frozen=True)
class LayaRouteResult:
    route: str
    confidence: float
    model: str = "laya-system1"


class LayaSystem1Client:
    """HTTP client calling the local Laya System 1 sidecar (/route)."""

    def __init__(
        self,
        url: str = "http://127.0.0.1:8002",
        confidence_threshold: float = 0.65,
        timeout_seconds: float = 2.0,
        http_client: Optional[Any] = None,
    ):
        self.url = (url or "http://127.0.0.1:8002").rstrip("/")
        self.confidence_threshold = float(confidence_threshold)
        self.timeout_seconds = float(timeout_seconds)
        self._client = http_client or httpx.Client(timeout=self.timeout_seconds, trust_env=False)

    def classify(self, user_input: str) -> Optional[LayaRouteResult]:
        """Classify user_input via Laya System 1; return None on low confidence or sidecar failure."""
        try:
            resp = self._client.post(f"{self.url}/route", json={"user_input": user_input})
            if getattr(resp, "status_code", 500) >= 400:
                logger.warning(f"Laya System 1 sidecar returned HTTP {resp.status_code}; falling back to System 2")
                return None
            data = resp.json()
            route = str(data.get("route", "")).strip().upper()
            confidence = float(data.get("confidence", 0.0))
            model = str(data.get("model") or "laya-system1")
            if route not in ("GREETING", "DOMAIN_QUERY"):
                return None
            if confidence < self.confidence_threshold:
                logger.info(
                    f"Laya System 1 confidence {confidence:.2f} < {self.confidence_threshold:.2f}; escalating to System 2"
                )
                return None
            return LayaRouteResult(route=route, confidence=confidence, model=model)
        except Exception as exc:
            logger.warning(f"Laya System 1 unavailable ({exc}); falling back to System 2")
            return None

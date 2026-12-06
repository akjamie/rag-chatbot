"""Standalone Laya System 1 decision/routing sidecar service (runs in .venv-laya)."""

import time
from typing import Any, Dict

from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="Laya System 1 Router", version="0.1.0")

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

_router_instance = None


def _get_router():
    global _router_instance
    if _router_instance is None:
        from laya import Router

        _router_instance = Router(preload=True)
    return _router_instance


class RouteRequest(BaseModel):
    user_input: str


@app.get("/health")
def health() -> Dict[str, Any]:
    return {"status": "ok", "model": "laya-system1"}


@app.post("/route")
def route_query(req: RouteRequest) -> Dict[str, Any]:
    start = time.perf_counter()
    router = _get_router()
    pred = router.predict({"message": req.user_input}, ROUTE_QUESTIONS)
    route_info = pred.get("route", {}) if isinstance(pred, dict) else {}
    choice = str(route_info.get("choice") or route_info.get("label") or "DOMAIN_QUERY").strip().upper()
    if choice not in ("GREETING", "DOMAIN_QUERY"):
        choice = "DOMAIN_QUERY"
    probs = route_info.get("probabilities") or {}
    confidence = float(
        route_info.get("confidence")
        or (probs.get(choice) if isinstance(probs, dict) else 0.0)
        or 0.0
    )
    duration_ms = int((time.perf_counter() - start) * 1000)
    return {
        "route": choice,
        "confidence": round(confidence, 4),
        "model": "laya-system1",
        "duration_ms": duration_ms,
    }

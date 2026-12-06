# Technical Design: laya-system-1-local-router

## Architecture & Component Interaction

```mermaid
flowchart LR
    QH["QueryHandler._route_query"] -->|router.enabled == true| LayaClient["LayaSystem1Client (utils/laya_router.py)"]
    LayaClient -->|POST /route| Sidecar["laya_service.py (:8002, .venv-laya)"]
    Sidecar -->|"route + calibrated confidence"| LayaClient
    LayaClient -->|"confidence >= threshold"| Return["Return GREETING | DOMAIN_QUERY ($0 API cost)"]
    LayaClient -->|"confidence < threshold OR timeout/error"| Sys2["Fallback: System 2 self.llm.invoke()"]
```

## Interface Contracts & Schemas
- Sidecar `POST /route`:
  - Request: `{"user_input": "string"}`
  - Response: `{"route": "GREETING" | "DOMAIN_QUERY", "confidence": 0.94, "model": "laya-system1", "duration_ms": 35}`
- `LayaSystem1Client.classify(user_input: str) -> Optional[LayaRouteResult]`:
  - Reuses a persistent `httpx.Client(timeout=timeout_seconds)`.
  - Returns `LayaRouteResult(route, confidence, model)` when `confidence >= confidence_threshold`, else `None` (triggering System 2 fallback).
  - Never raises on connection/timeout/HTTP errors: logs warning and returns `None` so chat availability is never degraded.
- `QueryHandler`:
  - Records `_last_router_model` (`"laya-system1"` vs System 2 model ID) and `_last_router_confidence` so `event: trace` (`node: "router"`) accurately attributes System 1 vs System 2.

## Security & Operational NFRs
- Fails open to System 2 LLM if the Laya sidecar is offline or unreachable, preserving 100% chat availability.
- Isolated `.venv-laya` preserves `tests/config/test_dependencies.py` exact pins.

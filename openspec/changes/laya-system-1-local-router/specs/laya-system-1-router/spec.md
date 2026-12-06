# Specification: laya-system-1-router

## Purpose
Provide a local Laya System 1 routing sidecar (`laya_service.py`), resilient `LayaSystem1Client` (`utils/laya_router.py`), and confidence-gated `QueryHandler._route_query` integration with System 2 fallback and `trace.v1` attribution.

## ADDED Requirements

### Requirement: Laya System 1 Client & Confidence-Gated Routing
`LayaSystem1Client.classify` MUST query the Laya sidecar `POST /route` endpoint and return the normalized route (`GREETING` | `DOMAIN_QUERY`) only when `confidence >= confidence_threshold`, returning `None` on low confidence or transport/HTTP errors.

#### Scenario: High-confidence Laya prediction routes without calling System 2 LLM
- **GIVEN** `router.enabled` is `True` and Laya sidecar returns `{"route": "GREETING", "confidence": 0.92, "model": "laya-system1"}` above threshold `0.65`
- **WHEN** `QueryHandler._route_query("hi", ...)` runs
- **THEN** it returns `"GREETING"`, records `model="laya-system1"`, and does not call `self.llm.invoke`

#### Scenario: Low-confidence or unreachable sidecar falls back to System 2 LLM
- **GIVEN** `router.enabled` is `True` and Laya sidecar returns `confidence: 0.40` (below `0.65`) or raises a connection timeout
- **WHEN** `QueryHandler._route_query("What is RAG?", ...)` runs
- **THEN** it falls back to `self.llm.invoke` and returns the normalized System 2 route

**Acceptance criteria**
- [ ] AC1: `LayaSystem1Client.classify` returns `LayaRouteResult` when `confidence >= threshold` and returns `None` on low confidence or HTTP/connection errors (test: tests/handler/test_laya_system1_router.py)
- [ ] AC2: `QueryHandler._route_query` skips `self.llm.invoke` on high-confidence Laya decision, falls back to `self.llm.invoke` when `classify` returns `None`, and attributes `model="laya-system1"` in `trace.v1` `router` frames (test: tests/handler/test_laya_system1_router.py)

### Requirement: CommonConfig Router Configuration
`CommonConfig.get_router_config()` MUST read `app.models.router` from `config/app.yaml`, defaulting `enabled` to `False` when omitted.

#### Scenario: CommonConfig resolves router settings safely
- **GIVEN** `config/app.yaml` defines `app.models.router`
- **WHEN** `CommonConfig().get_router_config()` is called
- **THEN** it returns `{enabled, type, url, confidence_threshold, timeout_seconds}`

**Acceptance criteria**
- [ ] AC3: `CommonConfig().get_router_config()` returns valid router settings and defaults `enabled=False` when `app.models.router` is absent (test: tests/handler/test_laya_system1_router.py)

## Constraints & NFRs
- Sidecar unavailability MUST never fail user chat requests (graceful System 2 fallback).
- `requirements.txt` pins remain unchanged.

## Out of Scope
- Downloading HuggingFace weights inside unit tests (all unit tests mock HTTP/sidecar responses).

## Test Strategy
- Unit tests in `tests/handler/test_laya_system1_router.py` covering `LayaSystem1Client`, `CommonConfig.get_router_config`, `QueryHandler._route_query` System 1 hit + System 2 fallback, and `trace.v1` `router` model attribution, plus full `pytest tests -v`.

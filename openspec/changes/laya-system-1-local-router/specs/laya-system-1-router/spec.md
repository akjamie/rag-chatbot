# Specification: laya-system-1-router

## Purpose
Provide an in-process Laya System 1 router (`LayaSystem1Router` in `utils/laya_router.py`) and confidence-gated `QueryHandler._route_query` integration with System 2 fallback and `trace.v1` attribution.

## ADDED Requirements

### Requirement: Laya System 1 Router & Confidence-Gated Routing
`LayaSystem1Router.classify` MUST run `laya.Router.predict` in-process and return the normalized route (`GREETING` | `DOMAIN_QUERY`) only when `confidence >= confidence_threshold`, returning `None` on low confidence or model errors.

#### Scenario: High-confidence Laya prediction routes without calling System 2 LLM
- **GIVEN** `router.enabled` is `True` and `LayaSystem1Router` predicts `{"route": {"choice": "GREETING", "confidence": 0.93}}` above threshold `0.65`
- **WHEN** `QueryHandler._route_query("hi", ...)` runs
- **THEN** it returns `"GREETING"`, records `model="laya-system1"`, and does not call `self.llm.invoke`

#### Scenario: Low-confidence or unavailable model falls back to System 2 LLM
- **GIVEN** `router.enabled` is `True` and `LayaSystem1Router` predicts `confidence: 0.41` (below `0.65`) or raises a runtime error
- **WHEN** `QueryHandler._route_query("What is RAG?", ...)` runs
- **THEN** it falls back to `self.llm.invoke` and returns the normalized System 2 route

**Acceptance criteria**
- [ ] AC1: `LayaSystem1Router.classify` returns `LayaRouteResult` when `confidence >= threshold` and returns `None` on low confidence or runtime errors (test: tests/handler/test_laya_system1_router.py)
- [ ] AC2: `QueryHandler._route_query` skips `self.llm.invoke` on high-confidence Laya decision, falls back to `self.llm.invoke` when `classify` returns `None`, and attributes `model="laya-system1"` in `trace.v1` `router` frames (test: tests/handler/test_laya_system1_router.py)

### Requirement: CommonConfig Router Configuration
`CommonConfig.get_router_config()` MUST read `app.models.router` from `config/app.yaml`, defaulting `enabled` to `False` when omitted.

#### Scenario: CommonConfig resolves router settings safely
- **GIVEN** `config/app.yaml` defines `app.models.router`
- **WHEN** `CommonConfig().get_router_config()` is called
- **THEN** it returns `{enabled, type, model, confidence_threshold, preload}`

**Acceptance criteria**
- [ ] AC3: `CommonConfig().get_router_config()` returns valid router settings and defaults `enabled=False` when `app.models.router` is absent (test: tests/handler/test_laya_system1_router.py)

## Constraints & NFRs
- Model unavailability MUST never fail user chat requests (graceful System 2 fallback).
- Single unified `venv` (`FlagEmbedding>=1.4.2`, `langchain-huggingface==1.3.0`, `laya>=0.5.12`).

## Out of Scope
- Downloading HuggingFace weights inside unit tests (all unit tests mock `laya.Router` predictions).

## Test Strategy
- Unit tests in `tests/handler/test_laya_system1_router.py` covering `LayaSystem1Router`, `CommonConfig.get_router_config`, `QueryHandler._route_query` System 1 hit + System 2 fallback, and `trace.v1` `router` model attribution, plus full `pytest tests -v`.

"""Tests for Laya System 1 greeting pre-filter, singleton caching, circuit breaker, shadow mode, and race-free tracing."""

import asyncio
from unittest.mock import MagicMock

from langchain_core.messages import AIMessage


def test_laya_asymmetric_threshold_shadow_and_circuit_breaker():
    """AC1: Only high-confidence GREETINGs short-circuit; DOMAIN_QUERY/shadow/errors escalate and trip circuit breaker."""
    from utils.laya_router import LayaSystem1Router

    mock_laya = MagicMock()
    router = LayaSystem1Router(
        model="convaiinnovations/laya",
        greeting_threshold=0.94,
        mode="active",
        max_consecutive_failures=3,
        cooldown_seconds=60.0,
        router_instance=mock_laya,
    )

    # 1) High-confidence GREETING hits System 1
    mock_laya.predict.return_value = {"answers": {"route": {"choice": "GREETING", "confidence": 0.99}}}
    res = router.classify("hi")
    assert res is not None
    assert res.route == "GREETING"
    assert res.confidence == 0.99
    assert res.model == "laya-system1"

    # 2) Below greeting_threshold (0.9233 < 0.94) -> escalates to System 2
    mock_laya.predict.return_value = {"answers": {"route": {"choice": "GREETING", "confidence": 0.9233}}}
    assert router.classify("hello world in python") is None

    # 3) DOMAIN_QUERY NEVER short-circuits (asymmetric error-cost safety)
    mock_laya.predict.return_value = {"answers": {"route": {"choice": "DOMAIN_QUERY", "confidence": 0.99}}}
    assert router.classify("What is RAG?") is None

    # 4) Shadow mode records prediction but always escalates (returns None)
    shadow_router = LayaSystem1Router(
        greeting_threshold=0.94,
        mode="shadow",
        router_instance=mock_laya,
    )
    mock_laya.predict.return_value = {"answers": {"route": {"choice": "GREETING", "confidence": 0.99}}}
    assert shadow_router.classify("hi") is None
    assert shadow_router.get_metrics()["shadow_predictions"] == 1

    # 5) Circuit breaker opens after 3 consecutive errors and skips further calls during cooldown
    mock_laya.predict.side_effect = RuntimeError("weights corrupted")
    for _ in range(3):
        assert router.classify("hi") is None
    metrics = router.get_metrics()
    assert metrics["circuit_open"] is True
    assert metrics["errors"] == 3
    calls_before = mock_laya.predict.call_count
    assert router.classify("hi") is None
    assert mock_laya.predict.call_count == calls_before
    assert router.get_metrics()["circuit_open_skips"] == 1


def test_laya_singleton_across_query_handlers():
    """AC2: Multiple per-request QueryHandler instances share the same singleton LayaSystem1Router (B1)."""
    from handler.generic_query_handler import QueryHandler
    from utils.laya_router import _SHARED_ROUTERS

    _SHARED_ROUTERS.clear()

    def _make_qh():
        qh = QueryHandler.__new__(QueryHandler)
        qh.config = MagicMock()
        qh.config.get_router_config.return_value = {
            "enabled": True,
            "type": "laya",
            "model": "convaiinnovations/laya",
            "revision": "ed6524f5ce8961e6b8dbd25004fa9b8ac8e80ec5",
            "mode": "active",
            "greeting_threshold": 0.94,
            "preload": False,
        }
        return qh

    r1 = _make_qh()._get_laya_router()
    r2 = _make_qh()._get_laya_router()
    assert r1 is not None
    assert r1 is r2


def test_query_handler_concurrent_trace_isolation_and_fallback():
    """AC3: Concurrent handle_async calls isolate router trace metadata without shared-state race conditions."""
    from handler.generic_query_handler import QueryHandler
    from utils.laya_router import LayaRouteResult

    qh = QueryHandler.__new__(QueryHandler)
    qh.logger = MagicMock()
    qh.llm = MagicMock(model="qwen3.8-flash")
    qh.llm.invoke.return_value = AIMessage(content="DOMAIN_QUERY")
    qh.semantic_router_prompt = "Route: {user_input}"
    qh.config = MagicMock()
    qh.config.get_query_config.return_value = True

    def _classify_side_effect(text):
        if text == "hi":
            return LayaRouteResult(route="GREETING", confidence=0.994, model="laya-system1")
        return None

    mock_laya = MagicMock()
    mock_laya.classify.side_effect = _classify_side_effect
    qh.laya_router = mock_laya
    qh._handle_greeting = MagicMock(return_value={"answer": "Hello!", "citations": [], "suggested_questions": []})

    async def _domain_stub(user_input, user_id, session_id, request_id, persist=True):
        return {"answer": "RAG answer", "citations": [], "suggested_questions": []}

    qh._process_domain_query_async = _domain_stub

    async def _run_concurrent():
        t_greet, t_domain = [], []
        await asyncio.gather(
            qh.handle_async("hi", "u1", "s1", "r1", trace_callback=t_greet.append, trace_id="tg"),
            qh.handle_async("What is RAG?", "u2", "s2", "r2", trace_callback=t_domain.append, trace_id="td"),
        )
        return t_greet, t_domain

    t_greet, t_domain = asyncio.run(_run_concurrent())
    greet_end = next(f for f in t_greet if f["node"] == "router" and f["phase"] == "end")
    domain_end = next(f for f in t_domain if f["node"] == "router" and f["phase"] == "end")
    assert greet_end["model"] == "laya-system1"
    assert greet_end["output"]["confidence"] == 0.994
    assert domain_end["model"] == "qwen3.8-flash"
    assert "confidence" not in domain_end["output"]


def test_common_config_get_router_config():
    """AC4: CommonConfig.get_router_config reads app.models.router and defaults enabled=False when absent."""
    from config.common_settings import CommonConfig

    cfg = CommonConfig()
    router_cfg = cfg.get_router_config()
    assert router_cfg["type"] == "laya"
    assert router_cfg["model"] == "convaiinnovations/laya"
    assert router_cfg["revision"] == "ed6524f5ce8961e6b8dbd25004fa9b8ac8e80ec5"
    assert router_cfg["mode"] == "active"
    assert router_cfg["greeting_threshold"] == 0.94
    assert router_cfg["preload"] is False

    cfg_missing = CommonConfig.__new__(CommonConfig)
    cfg_missing.config = {"app": {"models": {}}}
    assert cfg_missing.get_router_config()["enabled"] is False

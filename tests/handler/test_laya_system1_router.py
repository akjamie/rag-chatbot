"""Tests for Laya System 1 greeting pre-filter: contract, boundaries, concurrency, shadow logs, and kill switch."""

import asyncio
import inspect
import threading
import time
from unittest.mock import MagicMock, patch

from langchain_core.messages import AIMessage
import pytest


def test_laya_router_real_sdk_contract():
    """A1/M-3: Verify real laya.Router.__init__, .load, and .predict accept the exact kwargs used."""
    from laya import Router

    init_params = inspect.signature(Router.__init__).parameters
    for required_param in ("preload", "default", "revision", "models"):
        assert required_param in init_params, f"Missing parameter {required_param} in laya.Router.__init__"

    load_params = inspect.signature(Router.load).parameters
    assert "name" in load_params

    predict_params = inspect.signature(Router.predict).parameters
    assert "model" in predict_params


def test_laya_threshold_boundaries_preguard_and_schema_errors():
    """AC1: Boundary 0.939/0.94/0.941, pre-guards, 0.0 confidence, and unparsable payload breaker."""
    from utils.laya_router import LayaSystem1Router

    mock_laya = MagicMock()
    router = LayaSystem1Router(
        greeting_threshold=0.94,
        mode="active",
        max_consecutive_failures=3,
        cooldown_seconds=60.0,
        router_instance=mock_laya,
    )

    # 1) High-confidence GREETING hits System 1 and explicitly pins model="multilingual"
    mock_laya.predict.return_value = {"answers": {"route": {"choice": "GREETING", "confidence": 0.99}}}
    res = router.classify("hi")
    assert res.confidence == 0.99
    assert mock_laya.predict.call_args.kwargs.get("model") == "multilingual"

    # Not-ready router never loads on the request path (M-2)
    cold_router = LayaSystem1Router(mode="shadow", preload=False)
    with patch.object(cold_router, "warmup_background") as mock_warm:
        act, sh = cold_router.classify_with_shadow("hi")
        assert act is None
        assert sh is not None and sh.skipped_reason == "not_ready"
        assert cold_router.get_metrics()["not_ready_skips"] == 1
        mock_warm.assert_called_once()

    mock_laya.predict.return_value = {"answers": {"route": {"choice": "GREETING", "confidence": 0.939}}}
    assert router.classify("hi") is None

    mock_laya.predict.return_value = {"answers": {"route": {"choice": "GREETING", "confidence": 0.94}}}
    assert router.classify("hi").confidence == 0.94

    mock_laya.predict.return_value = {"answers": {"route": {"choice": "GREETING", "confidence": 0.941}}}
    assert router.classify("hi").confidence == 0.941

    # Explicit 0.0 confidence must NOT fall through to probabilities
    mock_laya.predict.return_value = {
        "answers": {"route": {"choice": "GREETING", "confidence": 0.0, "probabilities": {"GREETING": 0.99}}}
    }
    assert router.classify("hi") is None

    # Probabilities fallback when confidence is None
    mock_laya.predict.return_value = {
        "answers": {"route": {"choice": "GREETING", "confidence": None, "probabilities": {"GREETING": 0.96}}}
    }
    assert router.classify("hi").confidence == 0.96

    # Deterministic pre-guards skip predict() completely
    calls_before = mock_laya.predict.call_count
    for blocked in (
        "What is RAG?",
        "你好？",
        "error 500",
        "check https://example.com",
        "```python\nhi\n```",
        "hi " + ("a" * 45),
    ):
        assert router.classify(blocked) is None
    assert mock_laya.predict.call_count == calls_before
    assert router.get_metrics()["preguard_skips"] == 6

    # Recovery after <3 errors resets _consecutive_failures
    mock_laya.predict.return_value = {"answers": {"route": {"choice": "NONE"}}}
    assert router.classify("hi") is None
    assert router.classify("hi") is None
    mock_laya.predict.return_value = {"answers": {"route": {"choice": "GREETING", "confidence": 0.98}}}
    assert router.classify("hi") is not None
    assert router._consecutive_failures == 0

    # 3 consecutive unparsable/invalid payloads trip the circuit breaker
    mock_laya.predict.return_value = {"answers": {"route": {"choice": "INVALID_CLASS", "confidence": 0.99}}}
    for _ in range(3):
        assert router.classify("hi") is None
    assert router.get_metrics()["circuit_open"] is True
    calls_at_trip = mock_laya.predict.call_count
    assert router.classify("hi") is None
    assert mock_laya.predict.call_count == calls_at_trip
    assert router.get_metrics()["circuit_open_skips"] == 1


def test_laya_singleton_and_concurrent_first_load():
    """AC2: Concurrent ensure_ready loads once; get_metrics does not block behind _load_lock."""
    from handler.generic_query_handler import QueryHandler
    from utils.laya_router import LayaSystem1Router, _SHARED_ROUTERS

    _SHARED_ROUTERS.clear()
    load_count = 0
    fake_router_instance = MagicMock()

    def _fake_router_cls(**kwargs):
        nonlocal load_count
        load_count += 1
        time.sleep(0.05)
        return fake_router_instance

    router = LayaSystem1Router(mode="shadow", preload=False)
    with patch("laya.Router", side_effect=_fake_router_cls):
        threads = [threading.Thread(target=router.ensure_ready) for _ in range(8)]
        for t in threads:
            t.start()
        # Metrics call must remain non-blocking while _load_lock is held
        metrics = router.get_metrics()
        assert "ready" in metrics
        for t in threads:
            t.join()

    assert load_count == 1
    assert router.is_ready() is True

    def _make_qh():
        qh = QueryHandler.__new__(QueryHandler)
        qh.config = MagicMock()
        qh.config.get_router_config.return_value = {
            "enabled": True,
            "type": "laya",
            "model": "convaiinnovations/laya",
            "revision": "ed6524f5ce8961e6b8dbd25004fa9b8ac8e80ec5",
            "mode": "shadow",
            "greeting_threshold": 0.94,
            "preload": False,
        }
        return qh

    assert _make_qh()._get_laya_router() is _make_qh()._get_laya_router()


def test_query_handler_shadow_disagreement_sync_and_concurrent_trace():
    """AC3: Shadow mode logs structured disagreement, sync handle() works, and async traces are isolated."""
    from handler.generic_query_handler import QueryHandler
    from utils.laya_router import LayaRouteResult, LayaSystem1Router

    qh = QueryHandler.__new__(QueryHandler)
    qh.logger = MagicMock()
    qh.llm = MagicMock(model="qwen3.8-flash")
    qh.llm.invoke.return_value = AIMessage(content="DOMAIN_QUERY")
    qh.semantic_router_prompt = "Route: {user_input}"
    qh.config = MagicMock()
    qh.config.get_query_config.return_value = True

    # Shadow disagreement logging (JSON)
    import json

    mock_sdk = MagicMock()
    mock_sdk.predict.return_value = {"answers": {"route": {"choice": "GREETING", "confidence": 0.99}}}
    qh.laya_router = LayaSystem1Router(mode="shadow", greeting_threshold=0.94, router_instance=mock_sdk)
    route = qh._route_query("hello world in python", "u1", "s1", "r-shadow")
    assert route == "DOMAIN_QUERY"
    shadow_logs = []
    for call in qh.logger.info.call_args_list:
        arg = call.args[0]
        if isinstance(arg, str) and '"laya_shadow_eval"' in arg:
            shadow_logs.append(json.loads(arg))
    assert len(shadow_logs) == 1
    assert shadow_logs[0] == {
        "event": "laya_shadow_eval",
        "request_id": "r-shadow",
        "laya_choice": "GREETING",
        "laya_conf": 0.99,
        "skipped_reason": None,
        "llm_route": "DOMAIN_QUERY",
        "agree": False,
    }

    # Concurrent async trace isolation
    mock_active = MagicMock()
    mock_active.classify_with_shadow.side_effect = lambda txt: (
        (LayaRouteResult(route="GREETING", confidence=0.994, model="laya-system1"), None)
        if txt == "hi"
        else (None, None)
    )
    qh.laya_router = mock_active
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


def test_common_config_router_validation_and_env_kill_switch(monkeypatch):
    """AC4: Injected config resolves cleanly, invalid mode fails loudly, and ROUTER_ENABLED=false kills switch."""
    from config.common_settings import CommonConfig

    cfg = CommonConfig.__new__(CommonConfig)
    cfg.config = {
        "app": {
            "models": {
                "router": {
                    "enabled": True,
                    "type": "laya",
                    "model": "convaiinnovations/laya",
                    "revision": "rev123",
                    "mode": "shadow",
                    "greeting_threshold": 0.94,
                    "preload": False,
                }
            }
        }
    }
    resolved = cfg.get_router_config()
    assert resolved == {
        "enabled": True,
        "type": "laya",
        "model": "convaiinnovations/laya",
        "revision": "rev123",
        "mode": "shadow",
        "greeting_threshold": 0.94,
        "preload": False,
    }

    # Env kill switch
    monkeypatch.setenv("ROUTER_ENABLED", "false")
    assert cfg.get_router_config()["enabled"] is False
    monkeypatch.delenv("ROUTER_ENABLED", raising=False)

    # Invalid mode fails loudly
    cfg.config["app"]["models"]["router"]["mode"] = "invalid_typo"
    with pytest.raises(ValueError, match="Unsupported app.models.router.mode"):
        cfg.get_router_config()

    # Omitted router config fails closed
    cfg_missing = CommonConfig.__new__(CommonConfig)
    cfg_missing.config = {"app": {"models": {}}}
    assert cfg_missing.get_router_config()["enabled"] is False

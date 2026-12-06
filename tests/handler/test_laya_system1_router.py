"""Tests for Laya System 1 sidecar client, CommonConfig.get_router_config, and QueryHandler routing."""

import asyncio
from unittest.mock import MagicMock, patch

import httpx
from langchain_core.messages import AIMessage


def test_laya_system1_client_confidence_gate_and_fallback():
    """AC1: LayaSystem1Client returns LayaRouteResult above threshold and None on low confidence or error."""
    from utils.laya_router import LayaSystem1Client

    mock_http = MagicMock()
    ok_resp = MagicMock(status_code=200)
    ok_resp.json.return_value = {"route": "GREETING", "confidence": 0.93, "model": "laya-system1"}
    mock_http.post.return_value = ok_resp

    client = LayaSystem1Client(url="http://127.0.0.1:8002", confidence_threshold=0.65, http_client=mock_http)
    res = client.classify("hi")
    assert res is not None
    assert res.route == "GREETING"
    assert res.confidence == 0.93
    assert res.model == "laya-system1"

    # Below confidence threshold -> None (triggers System 2 fallback)
    low_resp = MagicMock(status_code=200)
    low_resp.json.return_value = {"route": "GREETING", "confidence": 0.41, "model": "laya-system1"}
    mock_http.post.return_value = low_resp
    assert client.classify("maybe") is None

    # Connection/timeout error -> None (never raises)
    mock_http.post.side_effect = httpx.ConnectError("sidecar down")
    assert client.classify("hi") is None


def test_query_handler_routes_via_laya_system1_and_falls_back_to_system2():
    """AC2: QueryHandler._route_query skips System 2 LLM on Laya hit, falls back on None, and attributes trace.v1."""
    from handler.generic_query_handler import QueryHandler
    from utils.laya_router import LayaRouteResult

    qh = QueryHandler.__new__(QueryHandler)
    qh.logger = MagicMock()
    qh.llm = MagicMock(model="qwen3.8-flash")
    qh.llm.invoke.return_value = AIMessage(content="DOMAIN_QUERY")
    qh.semantic_router_prompt = "Route: {user_input}"
    qh.config = MagicMock()
    qh.config.get_query_config.return_value = True
    qh.config.get_router_config.return_value = {
        "enabled": True,
        "type": "laya",
        "url": "http://127.0.0.1:8002",
        "confidence_threshold": 0.65,
        "timeout_seconds": 2.0,
    }

    mock_laya = MagicMock()
    mock_laya.classify.return_value = LayaRouteResult(route="GREETING", confidence=0.95, model="laya-system1")
    qh.laya_router = mock_laya

    # 1) High-confidence System 1 hit: zero System 2 LLM calls
    route = qh._route_query("hi", "u1", "s1", "r1")
    assert route == "GREETING"
    qh.llm.invoke.assert_not_called()
    assert qh._last_router_model == "laya-system1"

    # 2) Trace attribution in handle_async uses laya-system1
    qh._handle_greeting = MagicMock(return_value={"answer": "Hello!", "citations": [], "suggested_questions": []})
    traces = []
    asyncio.run(qh.handle_async("hi", "u1", "s1", "r1", trace_callback=traces.append, trace_id="t1"))
    router_end = next(f for f in traces if f["node"] == "router" and f["phase"] == "end")
    assert router_end["model"] == "laya-system1"

    # 3) Sidecar miss / low confidence -> falls back to System 2 LLM
    mock_laya.classify.return_value = None
    route_fb = qh._route_query("What is RAG?", "u1", "s1", "r1")
    assert route_fb == "DOMAIN_QUERY"
    qh.llm.invoke.assert_called_once()


def test_common_config_get_router_config():
    """AC3: CommonConfig.get_router_config reads app.models.router and defaults enabled=False when absent."""
    from config.common_settings import CommonConfig

    cfg = CommonConfig()
    router_cfg = cfg.get_router_config()
    assert router_cfg["type"] == "laya"
    assert router_cfg["url"] == "http://127.0.0.1:8002"
    assert router_cfg["confidence_threshold"] == 0.65

    cfg_missing = CommonConfig.__new__(CommonConfig)
    cfg_missing.config = {"app": {"models": {}}}
    assert cfg_missing.get_router_config()["enabled"] is False

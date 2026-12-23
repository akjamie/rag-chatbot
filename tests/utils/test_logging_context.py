"""Unit tests for MDC logging context merging and middleware ID propagation."""

from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from app import LoggingContextMiddleware
from utils.logging_util import clear_context, get_context, set_context


def test_set_context_merges_and_clear_resets():
    clear_context()
    set_context(user_id="u-1", session_id="sess_a", request_id="req_1")
    set_context(request_time_ms=123)
    ctx = get_context()
    assert ctx["user_id"] == "u-1"
    assert ctx["session_id"] == "sess_a"
    assert ctx["request_id"] == "req_1"
    assert ctx["request_time_ms"] == 123

    clear_context()
    assert get_context() == {}


def test_middleware_generates_ids_for_chat_stream_and_uses_verified_user_id():
    app = FastAPI()
    app.add_middleware(LoggingContextMiddleware)

    captured_ctx = {}

    @app.post("/chat/stream")
    async def stream_stub(request: Request):
        request.state.user_id = "oidc-verified-user"
        captured_ctx.update(get_context())
        return {"ok": True}

    client = TestClient(app)
    resp = client.post("/chat/stream", json={"user_input": "hi"})
    assert resp.status_code == 200
    assert resp.headers["X-Session-Id"].startswith("sess_")
    assert resp.headers["X-Request-Id"].startswith("req_")
    assert resp.headers["X-User-Id"] == "oidc-verified-user"
    assert captured_ctx["session_id"] == resp.headers["X-Session-Id"]
    assert captured_ctx["request_id"] == resp.headers["X-Request-Id"]
    # Context must be cleared after request completes
    assert get_context() == {}

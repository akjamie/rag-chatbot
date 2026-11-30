from contextlib import contextmanager
import asyncio
from unittest.mock import Mock, patch
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from conversation import Base
from conversation.conversation_history_helper import ConversationHistoryHelper
from conversation.repositories import ConversationHistoryRepository
from api.chat_history_routes import router as history_router
from api.chat_routes import router as chat_router
from handler.generic_query_handler import QueryHandler


def _make_in_memory_db_manager():
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)

    class _FakeDBManager:
        @contextmanager
        def session(self):
            s = SessionLocal()
            try:
                yield s
                s.commit()
            finally:
                s.close()

    return _FakeDBManager()


def test_dual_layer_history_persistence_and_read_model():
    """AC1: Plain-text response stored for LLM memory while citations/suggestions/metadata are preserved for UI."""
    db_manager = _make_in_memory_db_manager()
    repo = ConversationHistoryRepository(db_manager)
    helper = ConversationHistoryHelper(repo)

    citations = [{"marker": 1, "doc_id": "d1", "source": "guide.pdf", "page_no": 4}]
    suggestions = ["How does RRF work?"]
    meta = {"route": "fast_path", "confidence": 0.91}

    saved = helper.save_conversation(
        user_id="u1",
        session_id="s1",
        request_id="r1",
        user_input="What is RAG?",
        response="RAG retrieves grounded context [1].",
        citations=citations,
        suggested_questions=suggestions,
        turn_metadata=meta,
    )

    assert saved.response == "RAG retrieves grounded context [1]."
    assert saved.citations == citations
    assert saved.suggested_questions == suggestions
    assert saved.turn_metadata == meta

    # Verify GET /histories/{user_id}/{session_id} exposes structured fields on ConversationMessage
    app = FastAPI()
    app.include_router(history_router)
    client = TestClient(app)

    mock_cfg = Mock()
    mock_cfg.get_db_manager.return_value = db_manager
    with patch("api.chat_history_routes.base_config", mock_cfg):
        resp = client.get("/histories/u1/s1")
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert len(body["messages"]) == 1
        msg = body["messages"][0]
        assert msg["response"] == "RAG retrieves grounded context [1]."
        assert msg["citations"] == citations
        assert msg["suggested_questions"] == suggestions
        assert msg["metadata"] == meta


def test_typed_sse_event_stream_and_error_masking():
    """AC2: handle_stream and /stream emit named SSE events (status, citations, token, final, done) and mask errors."""
    handler = QueryHandler.__new__(QueryHandler)
    handler.logger = Mock()

    async def ok_async(**kwargs):
        return {
            "answer": "Hello SSE world",
            "citations": [{"marker": 1, "source": "doc.pdf"}],
            "suggested_questions": ["More?"],
            "metadata": {"route": "fast"},
        }

    handler.handle_async = ok_async

    async def collect():
        return [e async for e in handler.handle_stream("hi", "u1", "s1", "r1")]

    events = asyncio.run(collect())
    assert events[0].startswith("event: status\n")
    assert any(e.startswith("event: citations\n") for e in events)
    assert any(e.startswith("event: token\n") and '"delta":' in e for e in events)
    assert any(e.startswith("event: final\n") for e in events)
    assert events[-1] == "event: done\ndata: [DONE]\n\n"

    # Error path masks raw exception and terminates with event: done
    async def fail_async(**kwargs):
        raise RuntimeError("sensitive_internal_token")

    handler.handle_async = fail_async
    err_events = asyncio.run(collect())
    assert not any("sensitive_internal_token" in e for e in err_events)
    assert any(e.startswith("event: error\n") for e in err_events)
    assert err_events[-1] == "event: done\ndata: [DONE]\n\n"

    # Verify /stream route passes is_disconnected and streams named events
    app = FastAPI()
    app.include_router(chat_router)
    client = TestClient(app)
    with patch("api.chat_routes.base_config") as mock_cfg, \
         patch("api.chat_routes.QueryHandler") as MockHandler:
        mock_cfg.get_model.return_value = Mock()
        mock_cfg.get_vector_store.return_value = Mock()
        async def fake_stream(**kwargs):
            assert callable(kwargs.get("is_disconnected"))
            yield 'event: status\ndata: {"step": "processing"}\n\n'
            yield 'event: done\ndata: [DONE]\n\n'
        MockHandler.return_value.handle_stream = fake_stream
        r = client.post("/stream", json={"user_input": "hello"}, headers={"X-User-Id": "u1"})
        assert r.status_code == 200
        assert "event: status" in r.text
        assert "event: done" in r.text


def test_sse_client_disconnect_cancellation():
    """AC3: handle_stream halts cleanly when is_disconnected() returns True."""
    handler = QueryHandler.__new__(QueryHandler)
    handler.logger = Mock()

    async def ok_async(**kwargs):
        return {"answer": "A" * 120, "citations": [], "suggested_questions": [], "metadata": {}}

    handler.handle_async = ok_async

    calls = {"count": 0}
    async def disconnected_after_first():
        calls["count"] += 1
        return calls["count"] >= 3

    async def collect():
        return [
            e async for e in handler.handle_stream(
                "hi", "u1", "s1", "r1", is_disconnected=disconnected_after_first
            )
        ]

    events = asyncio.run(collect())
    assert events[0].startswith("event: status\n")
    assert not any(e.startswith("event: final\n") for e in events)

from contextlib import contextmanager
import asyncio
from unittest.mock import Mock, patch
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from conversation import Base, ensure_conversation_history_schema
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
        # Ownership check: mismatch X-User-Id -> 403
        forbidden = client.get("/histories/u1/s1", headers={"X-User-Id": "other_user"})
        assert forbidden.status_code == 403

        resp = client.get("/histories/u1/s1", headers={"X-User-Id": "u1"})
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert len(body["messages"]) == 1
        msg = body["messages"][0]
        assert msg["response"] == "RAG retrieves grounded context [1]."
        assert len(msg["citations"]) == 1
        assert msg["citations"][0]["source"] == "guide.pdf"
        assert msg["citations"][0]["page_no"] == 4
        assert msg["suggested_questions"] == suggestions
        assert msg["metadata"] == meta


def test_schema_migration_and_legacy_null_columns():
    """Verify ensure_conversation_history_schema migrates legacy tables and handles NULL JSON columns."""
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    with engine.begin() as conn:
        conn.execute(text("""
            CREATE TABLE conversation_history (
                id VARCHAR(128) PRIMARY KEY,
                user_id VARCHAR(128) NOT NULL,
                session_id VARCHAR(128) NOT NULL,
                request_id VARCHAR(128) NOT NULL,
                user_input TEXT NOT NULL,
                response TEXT NOT NULL,
                liked BOOLEAN,
                created_at DATETIME NOT NULL,
                modified_at DATETIME NOT NULL,
                is_deleted BOOLEAN NOT NULL,
                created_by VARCHAR(128) NOT NULL,
                modified_by VARCHAR(128) NOT NULL
            )
        """))
        conn.execute(text("""
            INSERT INTO conversation_history
            (id, user_id, session_id, request_id, user_input, response, liked, created_at, modified_at, is_deleted, created_by, modified_by)
            VALUES ('id1', 'u1', 's_legacy', 'r_legacy', 'legacy q', 'legacy a', NULL, '2026-01-01 00:00:00', '2026-01-01 00:00:00', 0, 'u1', 'u1')
        """))

    ensure_conversation_history_schema(engine)
    SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)

    class _LegacyDBManager:
        @contextmanager
        def session(self):
            s = SessionLocal()
            try:
                yield s
                s.commit()
            finally:
                s.close()

    app = FastAPI()
    app.include_router(history_router)
    client = TestClient(app)
    mock_cfg = Mock()
    mock_cfg.get_db_manager.return_value = _LegacyDBManager()
    with patch("api.chat_history_routes.base_config", mock_cfg):
        resp = client.get("/histories/u1/s_legacy")
        assert resp.status_code == 200, resp.text
        msg = resp.json()["messages"][0]
        assert msg["response"] == "legacy a"
        assert msg["citations"] == []
        assert msg["suggested_questions"] == []
        assert msg["metadata"] == {}


def test_typed_sse_event_stream_and_error_masking():
    """AC2: handle_stream and /stream emit named SSE events (status, citations, token, final, done) and mask errors."""
    handler = QueryHandler.__new__(QueryHandler)
    handler.logger = Mock()
    handler.conversation_helper = Mock()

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
    assert events[-1] == "event: done\ndata: {}\n\n"

    # Error path masks raw exception, includes request_id & persisted: false, and terminates with event: done
    async def fail_async(**kwargs):
        raise RuntimeError("sensitive_internal_token")

    handler.handle_async = fail_async
    err_events = asyncio.run(collect())
    assert not any("sensitive_internal_token" in e for e in err_events)
    assert any(e.startswith("event: error\n") and '"request_id": "r1"' in e and '"persisted": false' in e for e in err_events)
    assert err_events[-1] == "event: done\ndata: {}\n\n"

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
            yield 'event: status\ndata: {"step": "routing"}\n\n'
            yield 'event: done\ndata: {}\n\n'
        MockHandler.return_value.handle_stream = fake_stream
        r = client.post("/stream", json={"user_input": "hello"}, headers={"X-User-Id": "u1"})
        assert r.status_code == 200
        assert "event: status" in r.text
        assert "event: done" in r.text


def test_sse_client_disconnect_cancellation():
    """AC3: handle_stream cancels in-flight task when is_disconnected() returns True and persists cancelled status."""
    handler = QueryHandler.__new__(QueryHandler)
    handler.logger = Mock()
    handler.conversation_helper = Mock()

    cancelled_flag = {"cancelled": False}

    async def slow_async(**kwargs):
        try:
            await asyncio.sleep(5.0)
            return {"answer": "Should not complete", "citations": [], "suggested_questions": [], "metadata": {}}
        except asyncio.CancelledError:
            cancelled_flag["cancelled"] = True
            raise

    handler.handle_async = slow_async

    calls = {"count": 0}
    async def disconnect_during_flight():
        calls["count"] += 1
        return calls["count"] >= 3

    async def collect():
        return [
            e async for e in handler.handle_stream(
                "hi", "u1", "s1", "r1", is_disconnected=disconnect_during_flight
            )
        ]

    events = asyncio.run(collect())
    assert cancelled_flag["cancelled"] is True
    assert not any(e.startswith("event: final\n") for e in events)
    handler.conversation_helper.save_conversation.assert_called_once()
    saved_kwargs = handler.conversation_helper.save_conversation.call_args.kwargs
    assert saved_kwargs["turn_metadata"]["status"] == "cancelled"

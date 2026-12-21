"""Tests for V2 conversations/messages/runs/summaries, idempotency, backfill, context window, and V1 API."""

from contextlib import contextmanager
from datetime import datetime, UTC, timedelta
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from api.chat_history_routes import Citation
from api.conversations_v1_routes import router as v1_router
from conversation.context_manager import (
    ContextBudgetConfig,
    SessionContextManager,
    build_summary_slot,
    estimate_tokens,
    truncate_message_for_context,
)
from conversation.v2_models import ensure_v2_schema
from conversation.v2_repository import ConversationV2Repository


class _SqliteDbManager:
    def __init__(self):
        self.engine = create_engine(
            "sqlite:///:memory:",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
        ensure_v2_schema(self.engine)
        self._session_factory = sessionmaker(bind=self.engine, expire_on_commit=False)

    @contextmanager
    def session(self):
        sess = self._session_factory()
        try:
            yield sess
            sess.commit()
        except Exception:
            sess.rollback()
            raise
        finally:
            sess.close()


def test_citation_model_preserves_web_and_format_metadata():
    cit = Citation(
        marker=1,
        title="Qdrant Hybrid Search",
        source="https://qdrant.tech/docs",
        url="https://qdrant.tech/docs",
        source_type="web",
        content_type="text/markdown",
        sensitivity="public",
    )
    dumped = cit.model_dump()
    assert dumped["url"] == "https://qdrant.tech/docs"
    assert dumped["source_type"] == "web"
    assert dumped["content_type"] == "text/markdown"
    assert dumped["sensitivity"] == "public"


def test_v2_repository_pagination_ownership_idempotency_and_backfill():
    db = _SqliteDbManager()
    repo = ConversationV2Repository(db)

    conv = repo.create_conversation(user_id="user_a", title="Architecture Chat")
    assert conv["id"].startswith("conv_")

    # Ownership check blocks user_b
    assert repo.get_conversation(user_id="user_b", conversation_id=conv["id"]) is None

    # Create 14 messages (7 turns)
    msg_ids = []
    for i in range(1, 15):
        m = repo.create_message(
            user_id="user_a",
            conversation_id=conv["id"],
            role="user" if i % 2 == 1 else "assistant",
            content=f"message-{i}",
            parent_message_id=msg_ids[-1] if msg_ids else None,
        )
        msg_ids.append(m["id"])

    # Latest 6 messages returned chronologically (9..14, NOT 1..6!)
    latest, has_more = repo.get_messages(user_id="user_a", conversation_id=conv["id"], limit=6)
    assert has_more is True
    assert [m["content"] for m in latest] == [f"message-{i}" for i in range(9, 15)]

    # Idempotency lookup
    run = repo.create_run(
        user_id="user_a",
        conversation_id=conv["id"],
        user_message_id=msg_ids[0],
        idempotency_key="idem-123",
        trace_id="trace-xyz",
    )
    found = repo.find_run_by_idempotency("user_a", "idem-123")
    assert found is not None and found["id"] == run["id"]
    assert repo.find_run_by_idempotency("user_b", "idem-123") is None

    # Feedback
    fb = repo.update_message_feedback("user_a", msg_ids[-1], liked=False, reason="Incomplete citation")
    assert fb is not None and fb["liked"] is False and fb["feedback_reason"] == "Incomplete citation"

    # Idempotent backfill from legacy rows
    now = datetime.now(UTC)
    legacy = [
        SimpleNamespace(
            id="leg-1",
            user_id="user_a",
            session_id="sess-legacy-1",
            request_id="req-legacy-1",
            user_input="What is RAG?",
            response="RAG retrieves grounded context.",
            citations=[{"marker": 1, "source": "https://example.com", "url": "https://example.com", "source_type": "web"}],
            suggested_questions=["Q1?"],
            turn_metadata={"output_format": "markdown"},
            liked=True,
            is_deleted=False,
            created_at=now - timedelta(minutes=2),
            modified_at=now,
        )
    ]
    first = repo.backfill_from_legacy_rows(legacy)
    second = repo.backfill_from_legacy_rows(legacy)
    assert first == {"conversations": 1, "messages": 2, "runs": 1}
    assert second == {"conversations": 0, "messages": 0, "runs": 0}


def test_context_manager_keeps_latest_6_and_triggers_rolling_summary():
    db = _SqliteDbManager()
    repo = ConversationV2Repository(db)
    conv = repo.create_conversation(user_id="u1", title="Long Chat")

    for i in range(1, 15):
        repo.create_message(
            user_id="u1",
            conversation_id=conv["id"],
            role="user" if i % 2 == 1 else "assistant",
            content=f"Turn message {i} with technical details.",
        )

    mgr = SessionContextManager(
        repo,
        config=ContextBudgetConfig(
            recent_window_messages=6,
            summarize_after_unsummarized=8,
            max_history_tokens=6000,
            summary_target_tokens=800,
            per_message_cap_tokens=1500,
        ),
    )

    ctx = mgr.build_context("u1", conv["id"])
    assert len(ctx["recent_messages"]) == 6
    assert ctx["recent_messages"][0]["content"].startswith("Turn message 9")
    assert ctx["recent_messages"][-1]["content"].startswith("Turn message 14")
    assert ctx["unsummarized_count"] == 8
    assert ctx["should_summarize"] is True

    # Run rolling compression
    summary = mgr.compress_if_needed(
        conv["id"],
        summarize_fn=lambda prompt: "Summary: covered messages 1 through 8 with key decisions.",
    )
    assert summary is not None and summary["version"] == 1

    # After compression, unsummarized count drops to 0 and summary_slot is populated
    ctx_after = mgr.build_context("u1", conv["id"])
    assert ctx_after["unsummarized_count"] == 0
    assert ctx_after["should_summarize"] is False
    assert "<conversation_summary>" in ctx_after["summary_slot"]
    assert "covered messages 1 through 8" in ctx_after["summary_slot"]

    # Per-message truncation does not touch DB
    huge = "word " * 5000
    trimmed = truncate_message_for_context(huge, cap_tokens=1500)
    assert "truncated for context" in trimmed
    assert estimate_tokens(trimmed) < estimate_tokens(huge)


def test_v1_conversations_api_crud_and_ownership(monkeypatch):
    db = _SqliteDbManager()
    repo = ConversationV2Repository(db)
    monkeypatch.setattr("api.conversations_v1_routes._get_repo", lambda: repo)

    app = FastAPI()
    app.include_router(v1_router)
    client = TestClient(app)

    # Create
    r = client.post("/v1/conversations", json={"title": "My Conv"}, headers={"X-User-Id": "alice"})
    assert r.status_code == 201
    conv_id = r.json()["id"]
    assert conv_id.startswith("conv_")

    # List (alice sees it, bob does not)
    assert len(client.get("/v1/conversations", headers={"X-User-Id": "alice"}).json()["items"]) == 1
    assert len(client.get("/v1/conversations", headers={"X-User-Id": "bob"}).json()["items"]) == 0

    # Patch (pin + rename)
    pr = client.patch(
        f"/v1/conversations/{conv_id}",
        json={"title": "Renamed", "is_pinned": True},
        headers={"X-User-Id": "alice"},
    )
    assert pr.status_code == 200 and pr.json()["title"] == "Renamed" and pr.json()["is_pinned"] is True

    # Bob cannot delete Alice's conversation
    assert client.delete(f"/v1/conversations/{conv_id}", headers={"X-User-Id": "bob"}).status_code == 404

    # Alice soft deletes -> 204, list empty
    assert client.delete(f"/v1/conversations/{conv_id}", headers={"X-User-Id": "alice"}).status_code == 204
    assert len(client.get("/v1/conversations", headers={"X-User-Id": "alice"}).json()["items"]) == 0

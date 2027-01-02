"""Unit tests for lazy expiry and 4-rule daily retention reaper."""

from datetime import datetime, timedelta, UTC

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from conversation.v2_models import Conversation, Message, SessionAttachment, V2Base
from services.retention_cleanup import is_attachment_expired, run_retention_cleanup


def _make_session_factory():
    engine = create_engine("sqlite:///:memory:")
    V2Base.metadata.create_all(bind=engine)
    return sessionmaker(bind=engine)


def test_lazy_expiry_derived_from_expires_at():
    now = datetime.now(UTC)
    assert is_attachment_expired(now - timedelta(seconds=1), now=now) is True
    assert is_attachment_expired(now + timedelta(days=1), now=now) is False


def test_reaper_dry_run_performs_no_deletions():
    SessionLocal = _make_session_factory()
    now = datetime.now(UTC)
    deleted_keys = []

    with SessionLocal() as db:
        db.add(Conversation(id="conv_orphan", user_id="u1", status="active", updated_at=now - timedelta(hours=30)))
        db.add(
            SessionAttachment(
                attachment_id="att_orphan",
                user_id="u1",
                conversation_id="conv_orphan",
                storage_key="conv_orphan/att_orphan/a.txt",
                filename="a.txt",
                mime_type="text/plain",
                size_bytes=10,
                sha256="abc",
                unit_count=1,
                has_images=False,
                extracted_text="keep in dry run",
                status="ready",
                expires_at=now + timedelta(days=10),
            )
        )
        db.commit()

        summary = run_retention_cleanup(
            db,
            delete_object_fn=lambda k: deleted_keys.append(k),
            dry_run=True,
            now=now,
        )
        assert summary["orphan_conversations"] == 1
        assert len(deleted_keys) == 0
        assert db.query(Conversation).count() == 1


def test_reaper_executes_all_four_rules_and_respects_zero_disable():
    SessionLocal = _make_session_factory()
    now = datetime.now(UTC)
    deleted_keys = []

    with SessionLocal() as db:
        # Rule 1: orphan empty conversation (>24h)
        db.add(Conversation(id="conv_orphan", user_id="u1", status="active", updated_at=now - timedelta(hours=25)))
        # Rule 2: soft-deleted past 7d grace
        db.add(
            Conversation(
                id="conv_deleted",
                user_id="u1",
                status="deleted",
                deleted_at=now - timedelta(days=8),
                updated_at=now - timedelta(days=8),
            )
        )
        # Rule 3: inactive past 30d
        db.add(Conversation(id="conv_inactive", user_id="u1", status="active", updated_at=now - timedelta(days=31)))
        db.add(Message(id="msg_old", conversation_id="conv_inactive", role="user", content="hi"))
        # Rule 4: active conversation with expired attachment
        db.add(Conversation(id="conv_active", user_id="u1", status="active", updated_at=now - timedelta(hours=1)))
        db.add(Message(id="msg_new", conversation_id="conv_active", role="user", content="hi"))
        db.add(
            SessionAttachment(
                attachment_id="att_exp",
                user_id="u1",
                conversation_id="conv_active",
                storage_key="conv_active/att_exp/old.pdf",
                filename="old.pdf",
                mime_type="application/pdf",
                size_bytes=20,
                sha256="def",
                unit_count=1,
                has_images=False,
                extracted_text="purge me",
                status="ready",
                expires_at=now - timedelta(hours=1),
            )
        )
        db.commit()

        # First verify inactive_retention_days=0 disables Rule 3
        summary_disabled = run_retention_cleanup(
            db,
            delete_object_fn=lambda k: deleted_keys.append(k),
            inactive_retention_days=0,
            dry_run=True,
            now=now,
        )
        assert summary_disabled["inactive_conversations"] == 0

        summary = run_retention_cleanup(
            db,
            delete_object_fn=lambda k: deleted_keys.append(k),
            dry_run=False,
            now=now,
        )
        assert summary["orphan_conversations"] == 1
        assert summary["soft_deleted_conversations"] == 1
        assert summary["inactive_conversations"] == 1
        assert summary["expired_attachments_purged"] == 1
        assert "conv_active/att_exp/old.pdf" in deleted_keys
        remaining_att = db.query(SessionAttachment).filter_by(attachment_id="att_exp").one()
        assert remaining_att.extracted_text is None

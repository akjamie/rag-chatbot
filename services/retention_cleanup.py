"""Retention expiry helper and 4-rule daily cleanup reaper for sessions & attachments."""

from __future__ import annotations

from datetime import datetime, timedelta, UTC
from typing import Callable, Dict, Optional

from sqlalchemy.orm import Session

from conversation.v2_models import Conversation, Message, SessionAttachment
from services.attachment_metrics import attachment_metrics
from utils.logging_util import logger


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def is_attachment_expired(expires_at: datetime, *, now: Optional[datetime] = None) -> bool:
    """Derive attachment expiry lazily from expires_at (never stored as status='expired')."""
    current = _ensure_utc(now or datetime.now(UTC))
    return _ensure_utc(expires_at) <= current


def run_retention_cleanup(
    db: Session,
    *,
    delete_object_fn: Callable[[str], None],
    orphan_hours: int = 24,
    purge_grace_days: int = 7,
    inactive_retention_days: int = 30,
    dry_run: bool = False,
    batch_size: int = 200,
    now: Optional[datetime] = None,
) -> Dict[str, int]:
    """Execute the four retention cleanup rules in batches."""
    current = _ensure_utc(now or datetime.now(UTC))
    orphan_cutoff = current - timedelta(hours=orphan_hours)
    grace_cutoff = current - timedelta(days=purge_grace_days)

    counts = {
        "orphan_conversations": 0,
        "soft_deleted_conversations": 0,
        "inactive_conversations": 0,
        "expired_attachments_purged": 0,
    }

    # Pre-fetch conversations that have messages so orphan detection is DB-agnostic.
    conv_ids_with_messages = {
        row[0] for row in db.query(Message.conversation_id).distinct().all()
    }

    convs_to_delete: Dict[str, str] = {}

    # Rule 1: Orphan empty conversations (>24h, 0 messages)
    active_convs = (
        db.query(Conversation)
        .filter(Conversation.status != "deleted")
        .order_by(Conversation.updated_at.asc(), Conversation.id.asc())
        .limit(batch_size * 5)
        .all()
    )
    for conv in active_convs:
        updated = _ensure_utc(conv.updated_at)
        if conv.id not in conv_ids_with_messages and updated < orphan_cutoff:
            convs_to_delete[conv.id] = "orphan_conversations"
            counts["orphan_conversations"] += 1

    # Rule 2: Soft-deleted conversations past grace period (default 7d)
    deleted_convs = (
        db.query(Conversation)
        .filter(Conversation.status == "deleted")
        .order_by(Conversation.deleted_at.asc(), Conversation.id.asc())
        .limit(batch_size)
        .all()
    )
    for conv in deleted_convs:
        if conv.deleted_at is not None and _ensure_utc(conv.deleted_at) < grace_cutoff:
            convs_to_delete[conv.id] = "soft_deleted_conversations"
            counts["soft_deleted_conversations"] += 1

    # Rule 3: Inactive conversations past inactive_retention_days (0 disables)
    if inactive_retention_days > 0:
        inactive_cutoff = current - timedelta(days=inactive_retention_days)
        for conv in active_convs:
            if conv.id in convs_to_delete:
                continue
            if _ensure_utc(conv.updated_at) < inactive_cutoff:
                convs_to_delete[conv.id] = "inactive_conversations"
                counts["inactive_conversations"] += 1

    # Rule 4: Expired attachments in still-active conversations
    all_atts = (
        db.query(SessionAttachment)
        .order_by(SessionAttachment.expires_at.asc(), SessionAttachment.attachment_id.asc())
        .limit(batch_size * 5)
        .all()
    )
    expired_atts_to_purge = [
        att
        for att in all_atts
        if att.conversation_id not in convs_to_delete
        and is_attachment_expired(att.expires_at, now=current)
        and (att.extracted_text is not None or bool(att.storage_key))
    ]
    counts["expired_attachments_purged"] = len(expired_atts_to_purge)

    if dry_run:
        return counts

    # Cascade delete conversations + their attachments' MinIO objects
    if convs_to_delete:
        target_ids = list(convs_to_delete.keys())
        for att in db.query(SessionAttachment).filter(SessionAttachment.conversation_id.in_(target_ids)).all():
            if att.storage_key:
                try:
                    delete_object_fn(att.storage_key)
                except Exception as exc:
                    logger.warning(f"Retention reaper failed to delete MinIO object {att.storage_key}: {exc}")
        db.query(SessionAttachment).filter(SessionAttachment.conversation_id.in_(target_ids)).delete(
            synchronize_session=False
        )
        db.query(Message).filter(Message.conversation_id.in_(target_ids)).delete(synchronize_session=False)
        db.query(Conversation).filter(Conversation.id.in_(target_ids)).delete(synchronize_session=False)

    # Purge extracted_text & MinIO object for expired attachments in active conversations
    for att in expired_atts_to_purge:
        if att.storage_key:
            try:
                delete_object_fn(att.storage_key)
            except Exception as exc:
                logger.warning(f"Retention reaper failed to delete expired object {att.storage_key}: {exc}")
        att.extracted_text = None
        attachment_metrics.record_expired_hit()

    db.commit()
    return counts

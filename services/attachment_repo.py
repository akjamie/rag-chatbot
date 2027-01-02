"""SQLAlchemy repository backing AttachmentReaderTool and chat route active-set resolution."""

from __future__ import annotations

from datetime import datetime, UTC
from typing import Any, Callable, Dict, List, Optional

from sqlalchemy.orm import Session

from conversation.v2_models import Conversation, SessionAttachment


def _to_dict(row: SessionAttachment, conversation_user_id: Optional[str]) -> Dict[str, Any]:
    return {
        "attachment_id": row.attachment_id,
        "tenant_id": row.tenant_id,
        "user_id": row.user_id,
        "conversation_id": row.conversation_id,
        "conversation_user_id": conversation_user_id,
        "storage_key": row.storage_key,
        "filename": row.filename,
        "mime_type": row.mime_type,
        "size_bytes": row.size_bytes,
        "sha256": row.sha256,
        "page_count": row.page_count,
        "unit_count": row.unit_count,
        "has_images": row.has_images,
        "extracted_text": row.extracted_text,
        "status": row.status,
        "error_code": row.error_code,
        "expires_at": row.expires_at,
        "created_at": row.created_at,
        "toc_summary": f"{row.page_count or row.unit_count} unit(s)",
        "category": "image" if (row.mime_type or "").startswith("image/") else "document",
    }


class AttachmentRepository:
    """Thread-safe repository opening short-lived sessions per call."""

    def __init__(self, session_factory: Callable[[], Session]):
        self._session_factory = session_factory

    def get_attachment(self, attachment_id: str) -> Optional[Dict[str, Any]]:
        with self._session_factory() as db:
            row = db.query(SessionAttachment).filter_by(attachment_id=attachment_id).first()
            if row is None:
                return None
            conv = db.query(Conversation).filter_by(id=row.conversation_id).first()
            return _to_dict(row, conv.user_id if conv else None)

    def get_latest_active_attachment(self, conversation_id: str) -> Optional[Dict[str, Any]]:
        now = datetime.now(UTC)
        with self._session_factory() as db:
            row = (
                db.query(SessionAttachment)
                .filter(
                    SessionAttachment.conversation_id == conversation_id,
                    SessionAttachment.status == "ready",
                    SessionAttachment.expires_at > now,
                )
                .order_by(SessionAttachment.created_at.desc(), SessionAttachment.attachment_id.desc())
                .first()
            )
            if row is None:
                return None
            conv = db.query(Conversation).filter_by(id=conversation_id).first()
            return _to_dict(row, conv.user_id if conv else None)

    def list_active_attachments(self, conversation_id: str) -> List[Dict[str, Any]]:
        now = datetime.now(UTC)
        with self._session_factory() as db:
            conv = db.query(Conversation).filter_by(id=conversation_id).first()
            conv_user_id = conv.user_id if conv else None
            rows = (
                db.query(SessionAttachment)
                .filter(
                    SessionAttachment.conversation_id == conversation_id,
                    SessionAttachment.status == "ready",
                    SessionAttachment.expires_at > now,
                )
                .order_by(SessionAttachment.created_at.desc(), SessionAttachment.attachment_id.desc())
                .all()
            )
            return [_to_dict(row, conv_user_id) for row in rows]

    def find_not_ready_ids(self, conversation_id: str, attachment_ids: List[str]) -> List[str]:
        if not attachment_ids:
            return []
        with self._session_factory() as db:
            rows = (
                db.query(SessionAttachment.attachment_id)
                .filter(
                    SessionAttachment.conversation_id == conversation_id,
                    SessionAttachment.attachment_id.in_(attachment_ids),
                    SessionAttachment.status == "uploaded",
                )
                .all()
            )
            return [r[0] for r in rows]

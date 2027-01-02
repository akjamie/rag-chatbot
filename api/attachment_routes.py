"""Authenticated REST endpoints for chatbot session attachments (/v1/conversations/{id}/attachments)."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timedelta, UTC
import hashlib
import os
import threading
import time
from typing import Any, Callable, Dict, List, Optional
from urllib.parse import quote

from fastapi import APIRouter, Depends, File, Response, UploadFile
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session, sessionmaker

from api.auth import AuthUser, get_current_user
from config.common_settings import CommonConfig
from conversation.v2_models import Conversation, SessionAttachment, make_attachment_id
from services.attachment_acl import can_access_attachment
from services.attachment_parser import parse_attachment_bytes
from services.attachment_storage import AttachmentStorage, sanitize_image_bytes
from services.attachment_validation import AttachmentValidationError, validate_upload
from services.retention_cleanup import is_attachment_expired

router = APIRouter(prefix="/v1", tags=["attachments-v1"])
_base_config = CommonConfig()


def _error_response(error_code: str, message: str, status_code: int, **extra: Any) -> JSONResponse:
    payload: Dict[str, Any] = {"error_message": message, "error_code": error_code}
    payload.update(extra)
    return JSONResponse(status_code=status_code, content=payload)


def _retention_days() -> int:
    try:
        return max(1, int(os.getenv("ATTACHMENTS_RETENTION_DAYS", "30")))
    except ValueError:
        return 30


class InMemoryQuotaChecker:
    """Thread-safe quota & rate-limit checker (used in tests and Redis-unavailable fallback)."""

    def __init__(
        self,
        *,
        max_per_min: int = 20,
        max_per_day: int = 100,
        max_bytes_per_day: int = 200 * 1024 * 1024,
        max_per_conversation: int = 20,
    ):
        self.max_per_min = max_per_min
        self.max_per_day = max_per_day
        self.max_bytes_per_day = max_bytes_per_day
        self.max_per_conversation = max_per_conversation
        self._lock = threading.Lock()
        self._min_hits: Dict[str, List[float]] = defaultdict(list)
        self._day_hits: Dict[str, List[tuple[float, int]]] = defaultdict(list)

    def check_and_record(self, user_id: str, size_bytes: int, active_in_conversation: int) -> None:
        now = time.time()
        with self._lock:
            self._min_hits[user_id] = [t for t in self._min_hits[user_id] if now - t < 60]
            self._day_hits[user_id] = [(t, b) for t, b in self._day_hits[user_id] if now - t < 86400]
            if len(self._min_hits[user_id]) >= self.max_per_min:
                raise AttachmentValidationError(
                    "ATTACHMENT_QUOTA_EXCEEDED", "Upload rate limit exceeded (20/min).", 429
                )
            if len(self._day_hits[user_id]) >= self.max_per_day:
                raise AttachmentValidationError(
                    "ATTACHMENT_QUOTA_EXCEEDED", "Daily upload count limit exceeded.", 429
                )
            used_bytes = sum(b for _, b in self._day_hits[user_id])
            if used_bytes + size_bytes > self.max_bytes_per_day:
                raise AttachmentValidationError(
                    "ATTACHMENT_QUOTA_EXCEEDED", "Daily upload byte limit exceeded.", 429
                )
            if active_in_conversation >= self.max_per_conversation:
                raise AttachmentValidationError(
                    "ATTACHMENT_QUOTA_EXCEEDED", "Conversation active attachment limit exceeded.", 429
                )
            self._min_hits[user_id].append(now)
            self._day_hits[user_id].append((now, size_bytes))


_DEFAULT_QUOTA_CHECKER = InMemoryQuotaChecker()
_DEFAULT_STORAGE: Optional[AttachmentStorage] = None


def get_db_session_factory() -> Callable[[], Session]:
    db_mgr = _base_config.get_db_manager()
    return sessionmaker(bind=db_mgr.engine)


def get_attachment_storage() -> AttachmentStorage:
    global _DEFAULT_STORAGE
    if _DEFAULT_STORAGE is None:
        _DEFAULT_STORAGE = AttachmentStorage()
    return _DEFAULT_STORAGE


def get_quota_checker() -> InMemoryQuotaChecker:
    return _DEFAULT_QUOTA_CHECKER


def _serialize_row(row: SessionAttachment) -> Dict[str, Any]:
    return {
        "attachment_id": row.attachment_id,
        "status": row.status,
        "filename": row.filename,
        "mime_type": row.mime_type,
        "size_bytes": row.size_bytes,
        "page_count": row.page_count,
        "unit_count": row.unit_count,
        "error_code": row.error_code,
        "expires_at": row.expires_at.isoformat() if row.expires_at else None,
    }


@router.post("/conversations/{conversation_id}/attachments", status_code=201)
async def upload_attachment(
    conversation_id: str,
    file: UploadFile = File(...),
    user: AuthUser = Depends(get_current_user),
    session_factory: Callable[[], Session] = Depends(get_db_session_factory),
    storage: AttachmentStorage = Depends(get_attachment_storage),
    quota: InMemoryQuotaChecker = Depends(get_quota_checker),
):
    raw_bytes = await file.read()
    try:
        validated = validate_upload(file.filename or "attachment", raw_bytes, file.content_type)
        if validated.category == "image":
            raw_bytes = sanitize_image_bytes(raw_bytes, validated.mime_type)
    except AttachmentValidationError as exc:
        return _error_response(exc.error_code, exc.message, exc.status_code)

    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    now = datetime.now(UTC)

    with session_factory() as db:
        conv = db.query(Conversation).filter(Conversation.id == conversation_id).first()
        if conv is None:
            conv = Conversation(
                id=conversation_id,
                user_id=user.user_id,
                status="active",
                created_at=now,
                updated_at=now,
            )
            db.add(conv)
            db.flush()
        elif conv.user_id != user.user_id:
            return _error_response("ATTACHMENT_FORBIDDEN", "Access denied.", 403)

        # Idempotent dedup strictly within the same conversation (never cross-user)
        existing = (
            db.query(SessionAttachment)
            .filter(
                SessionAttachment.conversation_id == conversation_id,
                SessionAttachment.sha256 == sha256,
            )
            .first()
        )
        if existing is not None and not is_attachment_expired(existing.expires_at, now=now):
            return JSONResponse(status_code=201, content=_serialize_row(existing))

        active_count = (
            db.query(SessionAttachment)
            .filter(
                SessionAttachment.conversation_id == conversation_id,
                SessionAttachment.status == "ready",
                SessionAttachment.expires_at > now,
            )
            .count()
        )
        try:
            quota.check_and_record(user.user_id, len(raw_bytes), active_count)
        except AttachmentValidationError as exc:
            return _error_response(exc.error_code, exc.message, exc.status_code)

        att_id = make_attachment_id()
        storage_key = f"{conversation_id}/{att_id}/{validated.filename}"
        storage.put_bytes(storage_key, raw_bytes, validated.mime_type)

        row = SessionAttachment(
            attachment_id=att_id,
            tenant_id=user.tenant_id,
            user_id=user.user_id,
            conversation_id=conversation_id,
            storage_key=storage_key,
            filename=validated.filename,
            mime_type=validated.mime_type,
            size_bytes=len(raw_bytes),
            sha256=sha256,
            unit_count=1,
            has_images=(validated.category == "image"),
            status="uploaded",
            expires_at=now + timedelta(days=_retention_days()),
            created_at=now,
        )
        db.add(row)
        db.commit()

        try:
            parsed = parse_attachment_bytes(validated.mime_type, raw_bytes)
            row.page_count = parsed.page_count
            row.unit_count = parsed.unit_count
            row.has_images = parsed.has_images
            row.extracted_text = parsed.extracted_text
            row.parse_ms = parsed.parse_ms
            row.status = "ready"
            db.commit()
            return JSONResponse(status_code=201, content=_serialize_row(row))
        except AttachmentValidationError as exc:
            row.status = "failed"
            row.error_code = exc.error_code
            db.commit()
            return _error_response(
                exc.error_code,
                exc.message,
                exc.status_code,
                attachment_id=row.attachment_id,
                status="failed",
            )


@router.get("/conversations/{conversation_id}/attachments/{attachment_id}")
def get_attachment_metadata(
    conversation_id: str,
    attachment_id: str,
    user: AuthUser = Depends(get_current_user),
    session_factory: Callable[[], Session] = Depends(get_db_session_factory),
):
    with session_factory() as db:
        conv = db.query(Conversation).filter(Conversation.id == conversation_id).first()
        row = db.query(SessionAttachment).filter(SessionAttachment.attachment_id == attachment_id).first()
        if not conv or not row:
            return _error_response("ATTACHMENT_NOT_FOUND", "Attachment not found.", 404)
        if not can_access_attachment(
            user=user,
            conversation_user_id=conv.user_id,
            attachment_user_id=row.user_id,
            attachment_conversation_id=row.conversation_id,
            requested_conversation_id=conversation_id,
            attachment_tenant_id=row.tenant_id,
        ):
            return _error_response("ATTACHMENT_FORBIDDEN", "Access denied.", 403)
        if is_attachment_expired(row.expires_at):
            return _error_response("ATTACHMENT_EXPIRED", "Attachment has expired.", 410)
        return _serialize_row(row)


@router.get("/conversations/{conversation_id}/attachments/{attachment_id}/preview")
def preview_attachment(
    conversation_id: str,
    attachment_id: str,
    user: AuthUser = Depends(get_current_user),
    session_factory: Callable[[], Session] = Depends(get_db_session_factory),
    storage: AttachmentStorage = Depends(get_attachment_storage),
):
    with session_factory() as db:
        conv = db.query(Conversation).filter(Conversation.id == conversation_id).first()
        row = db.query(SessionAttachment).filter(SessionAttachment.attachment_id == attachment_id).first()
        if not conv or not row:
            return _error_response("ATTACHMENT_NOT_FOUND", "Attachment not found.", 404)
        if not can_access_attachment(
            user=user,
            conversation_user_id=conv.user_id,
            attachment_user_id=row.user_id,
            attachment_conversation_id=row.conversation_id,
            requested_conversation_id=conversation_id,
            attachment_tenant_id=row.tenant_id,
        ):
            return _error_response("ATTACHMENT_FORBIDDEN", "Access denied.", 403)
        if is_attachment_expired(row.expires_at):
            return _error_response("ATTACHMENT_EXPIRED", "Attachment has expired.", 410)
        data = storage.get_bytes(row.storage_key)
        encoded_name = quote(row.filename)
        return Response(
            content=data,
            media_type=row.mime_type,
            headers={"Content-Disposition": f"attachment; filename*=UTF-8''{encoded_name}"},
        )


@router.delete("/conversations/{conversation_id}/attachments/{attachment_id}")
def delete_attachment(
    conversation_id: str,
    attachment_id: str,
    user: AuthUser = Depends(get_current_user),
    session_factory: Callable[[], Session] = Depends(get_db_session_factory),
    storage: AttachmentStorage = Depends(get_attachment_storage),
):
    with session_factory() as db:
        conv = db.query(Conversation).filter(Conversation.id == conversation_id).first()
        row = db.query(SessionAttachment).filter(SessionAttachment.attachment_id == attachment_id).first()
        if not conv or not row:
            return _error_response("ATTACHMENT_NOT_FOUND", "Attachment not found.", 404)
        if not can_access_attachment(
            user=user,
            conversation_user_id=conv.user_id,
            attachment_user_id=row.user_id,
            attachment_conversation_id=row.conversation_id,
            requested_conversation_id=conversation_id,
            attachment_tenant_id=row.tenant_id,
        ):
            return _error_response("ATTACHMENT_FORBIDDEN", "Access denied.", 403)
        storage.delete_object(row.storage_key)
        db.delete(row)
        db.commit()
        return {"deleted": True, "attachment_id": attachment_id}

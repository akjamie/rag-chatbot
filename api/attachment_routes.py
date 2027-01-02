"""Authenticated REST endpoints for chatbot session attachments (/v1/conversations/{id}/attachments)."""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from datetime import datetime, timedelta, UTC
import hashlib
import os
import threading
import time
from typing import Any, Callable, Dict, List, Optional
from urllib.parse import quote

from fastapi import APIRouter, Depends, File, Response, UploadFile
from fastapi.responses import JSONResponse
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from api.auth import AuthUser, get_current_user
from config.common_settings import CommonConfig
from conversation.v2_models import Conversation, SessionAttachment, make_attachment_id
from services.attachment_acl import can_access_attachment
from services.attachment_metrics import attachment_metrics
from services.attachment_parser import parse_attachment_bytes
from services.attachment_storage import AttachmentStorage, sanitize_image_bytes
from services.attachment_validation import (
    AttachmentValidationError,
    MAX_DOC_BYTES,
    validate_combined_limits,
    validate_upload,
)
from services.retention_cleanup import is_attachment_expired
from services.vision_probe import get_attachment_feature_state
from utils.logging_util import logger

router = APIRouter(prefix="/v1", tags=["attachments-v1"])
_base_config = CommonConfig()
_PARSE_EXECUTOR = ThreadPoolExecutor(max_workers=4, thread_name_prefix="att-parse")
INLINE_PARSE_BUDGET_SECONDS = 5.0
_STREAM_CHUNK_BYTES = 64 * 1024


def _error_response(error_code: str, message: str, status_code: int, **extra: Any) -> JSONResponse:
    payload: Dict[str, Any] = {"error_message": message, "error_code": error_code}
    payload.update(extra)
    return JSONResponse(status_code=status_code, content=payload)


def _retention_days() -> int:
    try:
        return max(1, int(os.getenv("ATTACHMENTS_RETENTION_DAYS", "30")))
    except ValueError:
        return 30


def _attachments_feature_enabled() -> bool:
    env_flag = os.getenv("FEATURES_ATTACHMENTS_ENABLED")
    if env_flag is not None:
        return env_flag.strip().lower() in {"1", "true", "yes", "on"}
    state = get_attachment_feature_state()
    if state.probe_ran:
        return state.enabled
    try:
        return bool(_base_config.get_query_config("features.attachments_enabled", False))
    except Exception:
        return False


def require_attachments_enabled() -> bool:
    return _attachments_feature_enabled()


class InMemoryQuotaChecker:
    """Thread-safe fallback quota & rate-limit checker (used in tests or Redis outage)."""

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


class RedisQuotaChecker:
    """Multi-worker Redis INCR+TTL quota checker with graceful fallback to in-memory."""

    def __init__(
        self,
        redis_client: Any,
        *,
        max_per_min: int = 20,
        max_per_day: int = 100,
        max_bytes_per_day: int = 200 * 1024 * 1024,
        max_per_conversation: int = 20,
        fallback: Optional[InMemoryQuotaChecker] = None,
    ):
        self._redis = redis_client
        self.max_per_min = max_per_min
        self.max_per_day = max_per_day
        self.max_bytes_per_day = max_bytes_per_day
        self.max_per_conversation = max_per_conversation
        self._fallback = fallback or InMemoryQuotaChecker(
            max_per_min=max_per_min,
            max_per_day=max_per_day,
            max_bytes_per_day=max_bytes_per_day,
            max_per_conversation=max_per_conversation,
        )

    def check_and_record(self, user_id: str, size_bytes: int, active_in_conversation: int) -> None:
        if active_in_conversation >= self.max_per_conversation:
            raise AttachmentValidationError(
                "ATTACHMENT_QUOTA_EXCEEDED", "Conversation active attachment limit exceeded.", 429
            )
        if self._redis is None:
            self._fallback.check_and_record(user_id, size_bytes, active_in_conversation)
            return
        try:
            now_int = int(time.time())
            min_key = f"att:rl:min:{user_id}:{now_int // 60}"
            day_key = f"att:rl:day:{user_id}:{now_int // 86400}"
            bytes_key = f"att:rl:bytes:{user_id}:{now_int // 86400}"

            min_cnt = self._redis.incr(min_key)
            if min_cnt == 1:
                self._redis.expire(min_key, 120)
            if min_cnt > self.max_per_min:
                raise AttachmentValidationError(
                    "ATTACHMENT_QUOTA_EXCEEDED", "Upload rate limit exceeded (20/min).", 429
                )

            day_cnt = self._redis.incr(day_key)
            if day_cnt == 1:
                self._redis.expire(day_key, 172800)
            if day_cnt > self.max_per_day:
                raise AttachmentValidationError(
                    "ATTACHMENT_QUOTA_EXCEEDED", "Daily upload count limit exceeded.", 429
                )

            used_bytes = self._redis.incrby(bytes_key, size_bytes)
            if used_bytes == size_bytes:
                self._redis.expire(bytes_key, 172800)
            if used_bytes > self.max_bytes_per_day:
                raise AttachmentValidationError(
                    "ATTACHMENT_QUOTA_EXCEEDED", "Daily upload byte limit exceeded.", 429
                )
        except AttachmentValidationError:
            raise
        except Exception as exc:
            logger.warning(f"Redis quota check unavailable, using in-memory fallback: {exc}")
            self._fallback.check_and_record(user_id, size_bytes, active_in_conversation)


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


def get_quota_checker() -> Any:
    redis_url = os.getenv("REDIS_URL")
    if redis_url:
        try:
            import redis

            client = redis.from_url(redis_url)
            return RedisQuotaChecker(client, fallback=_DEFAULT_QUOTA_CHECKER)
        except Exception:
            pass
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


async def _read_upload_bounded(file: UploadFile, max_bytes: int = MAX_DOC_BYTES) -> bytes:
    """Read UploadFile in chunks and abort immediately before unbounded RAM buffering."""
    chunks: List[bytes] = []
    total = 0
    while True:
        chunk = await file.read(_STREAM_CHUNK_BYTES)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise AttachmentValidationError(
                "ATTACHMENT_TOO_LARGE",
                f"Upload exceeds maximum allowed size ({max_bytes} bytes).",
                413,
            )
        chunks.append(chunk)
    return b"".join(chunks)


def _persist_parse_result(
    session_factory: Callable[[], Session],
    attachment_id: str,
    mime_type: str,
    data: bytes,
) -> Dict[str, Any]:
    parsed = parse_attachment_bytes(mime_type, data)
    attachment_metrics.record_parse_duration_ms(parsed.parse_ms)
    with session_factory() as db:
        row = db.query(SessionAttachment).filter_by(attachment_id=attachment_id).first()
        if row is None:
            return {}
        row.page_count = parsed.page_count
        row.unit_count = parsed.unit_count
        row.has_images = parsed.has_images
        row.extracted_text = parsed.extracted_text
        row.parse_ms = parsed.parse_ms
        row.status = "ready"
        row.error_code = None
        db.commit()
        return _serialize_row(row)


def _bg_finalize_parse(
    future: Any,
    session_factory: Callable[[], Session],
    attachment_id: str,
) -> None:
    try:
        future.result()
    except AttachmentValidationError as exc:
        with session_factory() as db:
            row = db.query(SessionAttachment).filter_by(attachment_id=attachment_id).first()
            if row is not None:
                row.status = "failed"
                row.error_code = exc.error_code
                db.commit()
    except Exception as exc:
        logger.warning(f"Background attachment parse failed for {attachment_id}: {exc}")
        with session_factory() as db:
            row = db.query(SessionAttachment).filter_by(attachment_id=attachment_id).first()
            if row is not None:
                row.status = "failed"
                row.error_code = "PARSE_CORRUPT"
                db.commit()


@router.post("/conversations/{conversation_id}/attachments", status_code=201)
async def upload_attachment(
    conversation_id: str,
    file: UploadFile = File(...),
    user: AuthUser = Depends(get_current_user),
    session_factory: Callable[[], Session] = Depends(get_db_session_factory),
    storage: AttachmentStorage = Depends(get_attachment_storage),
    quota: Any = Depends(get_quota_checker),
    enabled: bool = Depends(require_attachments_enabled),
):
    if not enabled:
        return _error_response("ATTACHMENTS_DISABLED", "Attachments feature is currently disabled.", 503)

    try:
        raw_bytes = await _read_upload_bounded(file, MAX_DOC_BYTES)
        validated = validate_upload(file.filename or "attachment", raw_bytes, file.content_type)
        if validated.category == "image":
            raw_bytes = sanitize_image_bytes(raw_bytes, validated.mime_type)
    except AttachmentValidationError as exc:
        attachment_metrics.record_upload_rejected(exc.error_code)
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

        active_rows = (
            db.query(SessionAttachment)
            .filter(
                SessionAttachment.conversation_id == conversation_id,
                SessionAttachment.status == "ready",
                SessionAttachment.expires_at > now,
            )
            .all()
        )
        try:
            quota.check_and_record(user.user_id, len(raw_bytes), len(active_rows))
            combined_items = [
                {
                    "category": "image" if (r.mime_type or "").startswith("image/") else "document",
                    "size_bytes": r.size_bytes,
                }
                for r in active_rows
            ] + [{"category": validated.category, "size_bytes": len(raw_bytes)}]
            validate_combined_limits(combined_items)
        except AttachmentValidationError as exc:
            attachment_metrics.record_upload_rejected(exc.error_code)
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
        try:
            db.commit()
        except IntegrityError:
            db.rollback()
            storage.delete_object(storage_key)
            existing = (
                db.query(SessionAttachment)
                .filter(
                    SessionAttachment.conversation_id == conversation_id,
                    SessionAttachment.sha256 == sha256,
                )
                .first()
            )
            if existing is not None:
                return JSONResponse(status_code=201, content=_serialize_row(existing))
            raise

    future = _PARSE_EXECUTOR.submit(_persist_parse_result, session_factory, att_id, validated.mime_type, raw_bytes)
    try:
        serialized = future.result(timeout=INLINE_PARSE_BUDGET_SECONDS)
        return JSONResponse(status_code=201, content=serialized)
    except FuturesTimeoutError:
        future.add_done_callback(lambda f: _bg_finalize_parse(f, session_factory, att_id))
        with session_factory() as db:
            row = db.query(SessionAttachment).filter_by(attachment_id=att_id).first()
            payload = _serialize_row(row) if row else {"attachment_id": att_id, "status": "uploaded"}
            payload["error_code"] = "PARSE_TIMEOUT"
            return JSONResponse(status_code=201, content=payload)
    except AttachmentValidationError as exc:
        with session_factory() as db:
            row = db.query(SessionAttachment).filter_by(attachment_id=att_id).first()
            if row is not None:
                row.status = "failed"
                row.error_code = exc.error_code
                db.commit()
        return _error_response(
            exc.error_code,
            exc.message,
            exc.status_code,
            attachment_id=att_id,
            status="failed",
        )


@router.get("/conversations/{conversation_id}/attachments/{attachment_id}")
def get_attachment_metadata(
    conversation_id: str,
    attachment_id: str,
    user: AuthUser = Depends(get_current_user),
    session_factory: Callable[[], Session] = Depends(get_db_session_factory),
    enabled: bool = Depends(require_attachments_enabled),
):
    if not enabled:
        return _error_response("ATTACHMENTS_DISABLED", "Attachments feature is currently disabled.", 503)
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
            attachment_metrics.record_expired_hit()
            return _error_response("ATTACHMENT_EXPIRED", "Attachment has expired.", 410)
        return _serialize_row(row)


@router.get("/conversations/{conversation_id}/attachments/{attachment_id}/preview")
def preview_attachment(
    conversation_id: str,
    attachment_id: str,
    user: AuthUser = Depends(get_current_user),
    session_factory: Callable[[], Session] = Depends(get_db_session_factory),
    storage: AttachmentStorage = Depends(get_attachment_storage),
    enabled: bool = Depends(require_attachments_enabled),
):
    if not enabled:
        return _error_response("ATTACHMENTS_DISABLED", "Attachments feature is currently disabled.", 503)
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
            attachment_metrics.record_expired_hit()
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
    enabled: bool = Depends(require_attachments_enabled),
):
    if not enabled:
        return _error_response("ATTACHMENTS_DISABLED", "Attachments feature is currently disabled.", 503)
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

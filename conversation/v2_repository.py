"""Repository for V2 conversations, messages, runs, and rolling summaries."""

from datetime import datetime, UTC
from typing import Any, Dict, List, Optional, Tuple

from sqlalchemy import and_, desc

from conversation.v2_models import (
    Conversation,
    ConversationSummary,
    Message,
    Run,
    ensure_v2_schema,
    make_conversation_id,
    make_message_id,
    make_run_id,
)

_VERIFIED_V2_ENGINES: set[int] = set()


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _conv_to_dict(obj: Conversation) -> Dict[str, Any]:
    return {
        "id": obj.id,
        "user_id": obj.user_id,
        "title": obj.title or "",
        "status": obj.status,
        "is_pinned": bool(obj.is_pinned),
        "metadata": obj.metadata_json or {},
        "created_at": obj.created_at.isoformat() if obj.created_at else None,
        "updated_at": obj.updated_at.isoformat() if obj.updated_at else None,
    }


def _msg_to_dict(obj: Message) -> Dict[str, Any]:
    return {
        "id": obj.id,
        "conversation_id": obj.conversation_id,
        "parent_message_id": obj.parent_message_id,
        "role": obj.role,
        "content": obj.content,
        "status": obj.status,
        "citations": obj.citations or [],
        "suggested_questions": obj.suggested_questions or [],
        "trace_summary": obj.trace_summary,
        "metadata": obj.metadata_json or {},
        "liked": obj.liked,
        "feedback_reason": obj.feedback_reason,
        "created_at": obj.created_at.isoformat() if obj.created_at else None,
        "updated_at": obj.updated_at.isoformat() if obj.updated_at else None,
    }


def _run_to_dict(obj: Run) -> Dict[str, Any]:
    return {
        "id": obj.id,
        "user_id": obj.user_id,
        "conversation_id": obj.conversation_id,
        "user_message_id": obj.user_message_id,
        "assistant_message_id": obj.assistant_message_id,
        "idempotency_key": obj.idempotency_key,
        "trace_id": obj.trace_id,
        "status": obj.status,
        "latency_ms": obj.latency_ms,
        "error_code": obj.error_code,
        "error_message": obj.error_message,
        "created_at": obj.created_at.isoformat() if obj.created_at else None,
        "finished_at": obj.finished_at.isoformat() if obj.finished_at else None,
    }


def _summary_to_dict(obj: ConversationSummary) -> Dict[str, Any]:
    return {
        "conversation_id": obj.conversation_id,
        "summary_text": obj.summary_text,
        "last_summarized_message_id": obj.last_summarized_message_id,
        "summary_token_count": obj.summary_token_count,
        "version": obj.version,
        "is_stale": bool(obj.is_stale),
        "updated_at": obj.updated_at.isoformat() if obj.updated_at else None,
    }


class ConversationV2Repository:
    def __init__(self, db_manager):
        self.db_manager = db_manager
        engine = getattr(db_manager, "engine", None)
        if engine is not None and id(engine) not in _VERIFIED_V2_ENGINES:
            ensure_v2_schema(engine)
            _VERIFIED_V2_ENGINES.add(id(engine))

    # --- Conversations ---

    def create_conversation(
        self,
        user_id: str,
        title: Optional[str] = None,
        conversation_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        now = _utcnow()
        conv = Conversation(
            id=conversation_id or make_conversation_id(),
            user_id=user_id,
            title=(title or "")[:255] if title is not None else None,
            status="active",
            is_pinned=False,
            metadata_json=metadata or {},
            created_at=now,
            updated_at=now,
        )
        with self.db_manager.session() as session:
            session.add(conv)
            session.flush()
            session.refresh(conv)
            return _conv_to_dict(conv)

    def ensure_conversation(
        self,
        user_id: str,
        conversation_id: str,
        title: Optional[str] = None,
    ) -> Dict[str, Any]:
        with self.db_manager.session() as session:
            existing = (
                session.query(Conversation)
                .filter(Conversation.id == conversation_id)
                .first()
            )
            if existing is not None:
                if existing.user_id != user_id:
                    raise PermissionError("Forbidden: conversation ownership mismatch")
                return _conv_to_dict(existing)
            now = _utcnow()
            conv = Conversation(
                id=conversation_id,
                user_id=user_id,
                title=(title or "")[:255] if title else None,
                status="active",
                is_pinned=False,
                metadata_json={},
                created_at=now,
                updated_at=now,
            )
            session.add(conv)
            session.flush()
            session.refresh(conv)
            return _conv_to_dict(conv)

    def get_conversation(self, user_id: str, conversation_id: str) -> Optional[Dict[str, Any]]:
        with self.db_manager.session() as session:
            conv = (
                session.query(Conversation)
                .filter(
                    Conversation.id == conversation_id,
                    Conversation.user_id == user_id,
                    Conversation.status != "deleted",
                )
                .first()
            )
            return _conv_to_dict(conv) if conv else None

    def list_conversations(
        self,
        user_id: str,
        status: str = "active",
        limit: int = 30,
        offset: int = 0,
    ) -> List[Dict[str, Any]]:
        with self.db_manager.session() as session:
            rows = (
                session.query(Conversation)
                .filter(Conversation.user_id == user_id, Conversation.status == status)
                .order_by(desc(Conversation.is_pinned), desc(Conversation.updated_at), desc(Conversation.id))
                .offset(offset)
                .limit(limit)
                .all()
            )
            return [_conv_to_dict(r) for r in rows]

    def update_conversation(
        self,
        user_id: str,
        conversation_id: str,
        title: Optional[str] = None,
        is_pinned: Optional[bool] = None,
        status: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        with self.db_manager.session() as session:
            conv = (
                session.query(Conversation)
                .filter(
                    Conversation.id == conversation_id,
                    Conversation.user_id == user_id,
                    Conversation.status != "deleted",
                )
                .first()
            )
            if not conv:
                return None
            if title is not None:
                conv.title = title[:255]
            if is_pinned is not None:
                conv.is_pinned = bool(is_pinned)
            if status in ("active", "archived", "deleted"):
                conv.status = status
                if status == "deleted":
                    conv.deleted_at = _utcnow()
            conv.updated_at = _utcnow()
            session.flush()
            session.refresh(conv)
            return _conv_to_dict(conv)

    def soft_delete_conversation(self, user_id: str, conversation_id: str) -> bool:
        with self.db_manager.session() as session:
            conv = (
                session.query(Conversation)
                .filter(
                    Conversation.id == conversation_id,
                    Conversation.user_id == user_id,
                    Conversation.status != "deleted",
                )
                .first()
            )
            if not conv:
                return False
            now = _utcnow()
            conv.status = "deleted"
            conv.deleted_at = now
            conv.updated_at = now
            session.flush()
            return True

    # --- Messages ---

    def create_message(
        self,
        user_id: str,
        conversation_id: str,
        role: str,
        content: str,
        parent_message_id: Optional[str] = None,
        status: str = "completed",
        citations: Optional[List[Dict[str, Any]]] = None,
        suggested_questions: Optional[List[str]] = None,
        trace_summary: Optional[Dict[str, Any]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        message_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        with self.db_manager.session() as session:
            conv = (
                session.query(Conversation)
                .filter(Conversation.id == conversation_id, Conversation.user_id == user_id)
                .first()
            )
            if not conv:
                raise PermissionError("Forbidden: conversation not found or ownership mismatch")
            now = _utcnow()
            msg = Message(
                id=message_id or make_message_id(),
                conversation_id=conversation_id,
                parent_message_id=parent_message_id,
                role=role,
                content=content,
                status=status,
                citations=citations or [],
                suggested_questions=suggested_questions or [],
                trace_summary=trace_summary,
                metadata_json=metadata or {},
                created_at=now,
                updated_at=now,
            )
            session.add(msg)
            conv.updated_at = now
            if role == "user" and not conv.title:
                conv.title = (content or "").strip()[:120]
            session.flush()
            session.refresh(msg)
            return _msg_to_dict(msg)

    def get_messages(
        self,
        user_id: str,
        conversation_id: str,
        limit: int = 50,
        before_id: Optional[str] = None,
    ) -> Tuple[List[Dict[str, Any]], bool]:
        """Fetch latest `limit` messages (optionally before `before_id`), returned oldest -> newest."""
        with self.db_manager.session() as session:
            conv = (
                session.query(Conversation)
                .filter(
                    Conversation.id == conversation_id,
                    Conversation.user_id == user_id,
                    Conversation.status != "deleted",
                )
                .first()
            )
            if not conv:
                return [], False

            q = session.query(Message).filter(Message.conversation_id == conversation_id)
            if before_id:
                anchor = session.query(Message).filter(Message.id == before_id).first()
                if anchor is not None:
                    q = q.filter(Message.id < anchor.id)

            rows = q.order_by(desc(Message.created_at), desc(Message.id)).limit(limit + 1).all()
            has_more = len(rows) > limit
            rows = rows[:limit]
            rows.reverse()
            return [_msg_to_dict(r) for r in rows], has_more

    def get_recent_window(self, user_id: str, conversation_id: str, window_size: int = 6) -> List[Dict[str, Any]]:
        """Return latest `window_size` completed messages in chronological order."""
        with self.db_manager.session() as session:
            conv = (
                session.query(Conversation)
                .filter(Conversation.id == conversation_id, Conversation.user_id == user_id)
                .first()
            )
            if not conv:
                return []
            rows = (
                session.query(Message)
                .filter(Message.conversation_id == conversation_id, Message.status == "completed")
                .order_by(desc(Message.created_at), desc(Message.id))
                .limit(window_size)
                .all()
            )
            rows.reverse()
            return [_msg_to_dict(r) for r in rows]

    def get_messages_to_summarize(
        self,
        conversation_id: str,
        last_summarized_message_id: Optional[str],
        keep_recent: int = 6,
    ) -> List[Dict[str, Any]]:
        """Return completed messages strictly older than the latest `keep_recent` window and newer than cursor."""
        with self.db_manager.session() as session:
            all_rows = (
                session.query(Message)
                .filter(Message.conversation_id == conversation_id, Message.status == "completed")
                .order_by(Message.created_at.asc(), Message.id.asc())
                .all()
            )
            if len(all_rows) <= keep_recent:
                return []
            candidates = all_rows[:-keep_recent]
            if last_summarized_message_id:
                start_idx = 0
                for idx, row in enumerate(candidates):
                    if row.id == last_summarized_message_id:
                        start_idx = idx + 1
                        break
                candidates = candidates[start_idx:]
            return [_msg_to_dict(r) for r in candidates]

    def update_message_feedback(
        self,
        user_id: str,
        message_id: str,
        liked: bool,
        reason: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        with self.db_manager.session() as session:
            msg = (
                session.query(Message)
                .join(Conversation, Message.conversation_id == Conversation.id)
                .filter(
                    Message.id == message_id,
                    Conversation.user_id == user_id,
                    Conversation.status != "deleted",
                )
                .first()
            )
            if not msg:
                return None
            msg.liked = liked
            if reason is not None:
                msg.feedback_reason = reason[:500]
            msg.updated_at = _utcnow()
            session.flush()
            session.refresh(msg)
            return _msg_to_dict(msg)

    # --- Runs & Idempotency ---

    def find_run_by_idempotency(self, user_id: str, idempotency_key: str) -> Optional[Dict[str, Any]]:
        if not idempotency_key:
            return None
        with self.db_manager.session() as session:
            run = (
                session.query(Run)
                .filter(and_(Run.user_id == user_id, Run.idempotency_key == idempotency_key))
                .first()
            )
            return _run_to_dict(run) if run else None

    def create_run(
        self,
        user_id: str,
        conversation_id: str,
        user_message_id: str,
        run_id: Optional[str] = None,
        idempotency_key: Optional[str] = None,
        trace_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        with self.db_manager.session() as session:
            run = Run(
                id=run_id or make_run_id(),
                user_id=user_id,
                conversation_id=conversation_id,
                user_message_id=user_message_id,
                idempotency_key=idempotency_key,
                trace_id=trace_id,
                status="running",
                created_at=_utcnow(),
            )
            session.add(run)
            session.flush()
            session.refresh(run)
            return _run_to_dict(run)

    def finalize_run(
        self,
        run_id: str,
        status: str,
        assistant_message_id: Optional[str] = None,
        latency_ms: Optional[int] = None,
        error_code: Optional[str] = None,
        error_message: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        with self.db_manager.session() as session:
            run = session.query(Run).filter(Run.id == run_id).first()
            if not run:
                return None
            run.status = status
            if assistant_message_id is not None:
                run.assistant_message_id = assistant_message_id
            if latency_ms is not None:
                run.latency_ms = latency_ms
            run.error_code = error_code
            run.error_message = error_message
            run.finished_at = _utcnow()
            session.flush()
            session.refresh(run)
            return _run_to_dict(run)

    # --- Rolling Summary ---

    def get_summary(self, conversation_id: str) -> Optional[Dict[str, Any]]:
        with self.db_manager.session() as session:
            row = (
                session.query(ConversationSummary)
                .filter(ConversationSummary.conversation_id == conversation_id)
                .first()
            )
            return _summary_to_dict(row) if row else None

    def upsert_summary(
        self,
        conversation_id: str,
        summary_text: str,
        last_summarized_message_id: str,
        summary_token_count: int,
        expected_version: Optional[int] = None,
    ) -> Optional[Dict[str, Any]]:
        with self.db_manager.session() as session:
            existing = (
                session.query(ConversationSummary)
                .filter(ConversationSummary.conversation_id == conversation_id)
                .first()
            )
            now = _utcnow()
            if existing is None:
                row = ConversationSummary(
                    conversation_id=conversation_id,
                    summary_text=summary_text,
                    last_summarized_message_id=last_summarized_message_id,
                    summary_token_count=summary_token_count,
                    version=1,
                    is_stale=False,
                    updated_at=now,
                )
                session.add(row)
                session.flush()
                session.refresh(row)
                return _summary_to_dict(row)

            if expected_version is not None and existing.version != expected_version:
                return None  # optimistic lock conflict

            existing.summary_text = summary_text
            existing.last_summarized_message_id = last_summarized_message_id
            existing.summary_token_count = summary_token_count
            existing.version += 1
            existing.is_stale = False
            existing.updated_at = now
            session.flush()
            session.refresh(existing)
            return _summary_to_dict(existing)

    def mark_summary_stale(self, conversation_id: str) -> None:
        with self.db_manager.session() as session:
            existing = (
                session.query(ConversationSummary)
                .filter(ConversationSummary.conversation_id == conversation_id)
                .first()
            )
            if existing:
                existing.is_stale = True
                existing.updated_at = _utcnow()
                session.flush()

    # --- Idempotent Backfill Helper ---

    def backfill_from_legacy_rows(self, legacy_rows: List[Any]) -> Dict[str, int]:
        """Idempotently migrate legacy conversation_history rows into V2 tables."""
        stats = {"conversations": 0, "messages": 0, "runs": 0}
        with self.db_manager.session() as session:
            for row in legacy_rows:
                conv_id = row.session_id
                conv = session.query(Conversation).filter(Conversation.id == conv_id).first()
                if conv is None:
                    conv = Conversation(
                        id=conv_id,
                        user_id=row.user_id,
                        title=(row.user_input or "").strip()[:120],
                        status="deleted" if getattr(row, "is_deleted", False) else "active",
                        is_pinned=False,
                        metadata_json={"backfilled": True},
                        created_at=row.created_at or _utcnow(),
                        updated_at=row.modified_at or row.created_at or _utcnow(),
                        deleted_at=(row.modified_at or _utcnow()) if getattr(row, "is_deleted", False) else None,
                    )
                    session.add(conv)
                    stats["conversations"] += 1

                user_msg_id = f"msg_u_{row.id}"
                asst_msg_id = f"msg_a_{row.id}"
                if session.query(Message).filter(Message.id == user_msg_id).first() is None:
                    session.add(Message(
                        id=user_msg_id,
                        conversation_id=conv_id,
                        parent_message_id=None,
                        role="user",
                        content=row.user_input or "",
                        status="completed",
                        created_at=row.created_at or _utcnow(),
                        updated_at=row.modified_at or row.created_at or _utcnow(),
                    ))
                    stats["messages"] += 1

                if session.query(Message).filter(Message.id == asst_msg_id).first() is None:
                    session.add(Message(
                        id=asst_msg_id,
                        conversation_id=conv_id,
                        parent_message_id=user_msg_id,
                        role="assistant",
                        content=row.response or "",
                        status="completed",
                        citations=row.citations or [],
                        suggested_questions=row.suggested_questions or [],
                        metadata_json=row.turn_metadata or {},
                        liked=row.liked,
                        created_at=row.modified_at or row.created_at or _utcnow(),
                        updated_at=row.modified_at or row.created_at or _utcnow(),
                    ))
                    stats["messages"] += 1

                if session.query(Run).filter(Run.id == row.request_id).first() is None:
                    session.add(Run(
                        id=row.request_id,
                        user_id=row.user_id,
                        conversation_id=conv_id,
                        user_message_id=user_msg_id,
                        assistant_message_id=asst_msg_id,
                        status="completed",
                        created_at=row.created_at or _utcnow(),
                        finished_at=row.modified_at or row.created_at or _utcnow(),
                    ))
                    stats["runs"] += 1

            session.flush()
        return stats

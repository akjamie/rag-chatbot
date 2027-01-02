"""V2 conversation, message, run, and summary SQLAlchemy models (expand-contract migration)."""

from datetime import datetime, UTC
from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    JSON,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import declarative_base

from utils.id_util import get_id

V2Base = declarative_base()

_JSON_VARIANT = JSON().with_variant(JSONB, "postgresql")


def _utcnow() -> datetime:
    return datetime.now(UTC)


def make_conversation_id() -> str:
    return f"conv_{get_id()}"


def make_message_id() -> str:
    return f"msg_{get_id()}"


def make_run_id() -> str:
    return f"run_{get_id()}"


def make_attachment_id() -> str:
    return f"att_{get_id()}"


class Conversation(V2Base):
    __tablename__ = "conversations"

    id = Column(String(128), primary_key=True)
    user_id = Column(String(128), nullable=False)
    title = Column(String(255), nullable=True)
    status = Column(String(32), nullable=False, default="active")  # active | archived | deleted
    is_pinned = Column(Boolean, nullable=False, default=False)
    metadata_json = Column("metadata", _JSON_VARIANT, nullable=True, default=dict)
    created_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow)
    updated_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow)
    deleted_at = Column(DateTime(timezone=True), nullable=True)

    __table_args__ = (
        Index("idx_conversations_user_list", "user_id", "status", "is_pinned", "updated_at"),
    )


class Message(V2Base):
    __tablename__ = "messages"

    id = Column(String(128), primary_key=True)
    conversation_id = Column(String(128), ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False)
    parent_message_id = Column(String(128), ForeignKey("messages.id", ondelete="SET NULL"), nullable=True)
    role = Column(String(32), nullable=False)  # user | assistant
    content = Column(Text, nullable=False, default="")
    status = Column(String(32), nullable=False, default="completed")  # streaming | completed | stopped | failed
    citations = Column(_JSON_VARIANT, nullable=True, default=list)
    suggested_questions = Column(_JSON_VARIANT, nullable=True, default=list)
    trace_summary = Column(_JSON_VARIANT, nullable=True)
    metadata_json = Column("metadata", _JSON_VARIANT, nullable=True, default=dict)
    liked = Column(Boolean, nullable=True)
    feedback_reason = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow)
    updated_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow)

    __table_args__ = (
        Index("idx_messages_conv_created", "conversation_id", "created_at", "id"),
    )


class Run(V2Base):
    __tablename__ = "runs"

    id = Column(String(128), primary_key=True)  # request_id / run_id
    user_id = Column(String(128), nullable=False)
    conversation_id = Column(String(128), ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False)
    user_message_id = Column(String(128), ForeignKey("messages.id", ondelete="CASCADE"), nullable=False)
    assistant_message_id = Column(String(128), ForeignKey("messages.id", ondelete="SET NULL"), nullable=True)
    idempotency_key = Column(String(255), nullable=True)
    trace_id = Column(String(128), nullable=True)
    status = Column(String(32), nullable=False, default="running")  # queued | running | completed | stopped | failed
    latency_ms = Column(Integer, nullable=True)
    error_code = Column(String(64), nullable=True)
    error_message = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow)
    finished_at = Column(DateTime(timezone=True), nullable=True)

    __table_args__ = (
        UniqueConstraint("user_id", "idempotency_key", name="uq_runs_user_idempotency"),
        Index("idx_runs_conversation", "conversation_id", "created_at"),
    )


class ConversationSummary(V2Base):
    __tablename__ = "conversation_summaries"

    conversation_id = Column(String(128), ForeignKey("conversations.id", ondelete="CASCADE"), primary_key=True)
    summary_text = Column(Text, nullable=False, default="")
    last_summarized_message_id = Column(String(128), nullable=False)
    summary_token_count = Column(Integer, nullable=False, default=0)
    version = Column(Integer, nullable=False, default=1)
    is_stale = Column(Boolean, nullable=False, default=False)
    updated_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow)


class SessionAttachment(V2Base):
    """Pure chatbot session attachment metadata (no KB / Qdrant / pgvector ingestion)."""

    __tablename__ = "session_attachments"

    attachment_id = Column(String(128), primary_key=True)
    tenant_id = Column(String(128), nullable=True)
    user_id = Column(String(128), nullable=False)
    conversation_id = Column(String(128), ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False)
    storage_key = Column(String(512), nullable=False)
    filename = Column(String(255), nullable=False)
    mime_type = Column(String(160), nullable=False)
    size_bytes = Column(Integer, nullable=False)
    sha256 = Column(String(64), nullable=False)
    page_count = Column(Integer, nullable=True)
    unit_count = Column(Integer, nullable=False, default=1)
    has_images = Column(Boolean, nullable=False, default=False)
    extracted_text = Column(Text, nullable=True)
    status = Column(String(32), nullable=False, default="uploaded")  # uploaded | ready | failed
    error_code = Column(String(64), nullable=True)
    parse_ms = Column(Integer, nullable=True)
    expires_at = Column(DateTime(timezone=True), nullable=False)
    created_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow)

    __table_args__ = (
        UniqueConstraint("conversation_id", "sha256", name="uq_session_attachments_conv_sha"),
        Index("idx_session_attachments_conv_active", "conversation_id", "status", "expires_at"),
        Index("idx_session_attachments_expires", "expires_at"),
    )


def ensure_v2_schema(engine) -> None:
    """Idempotently create V2 tables without altering legacy conversation_history."""
    if engine is None:
        return
    V2Base.metadata.create_all(bind=engine)

from sqlalchemy import Column, String, DateTime, Boolean, Text, JSON, inspect, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import declarative_base
from pydantic import BaseModel

Base = declarative_base()

_JSON_VARIANT = JSON().with_variant(JSONB, "postgresql")


class ConversationHistory(Base):
    __tablename__ = 'conversation_history'

    id = Column(String(128), primary_key=True)
    user_id = Column(String(128), nullable=False)
    session_id = Column(String(128), nullable=False)
    request_id = Column(String(128), nullable=False)
    user_input = Column(Text, nullable=False)
    response = Column(Text, nullable=False)
    citations = Column(_JSON_VARIANT, nullable=True, default=list)
    suggested_questions = Column(_JSON_VARIANT, nullable=True, default=list)
    turn_metadata = Column(_JSON_VARIANT, nullable=True, default=dict)
    liked = Column(Boolean, nullable=True)
    created_at = Column(DateTime, nullable=False)
    modified_at = Column(DateTime, nullable=False)
    is_deleted = Column(Boolean, nullable=False, default=False)
    created_by = Column(String(128), nullable=False)
    modified_by = Column(String(128), nullable=False)


def ensure_conversation_history_schema(engine) -> None:
    """Idempotently add Dual-Layer JSON columns if an existing table lacks them."""
    if engine is None:
        return
    inspector = inspect(engine)
    if not inspector.has_table(ConversationHistory.__tablename__):
        return
    existing = {col["name"] for col in inspector.get_columns(ConversationHistory.__tablename__)}
    dialect = engine.dialect.name
    col_type = "JSONB" if dialect == "postgresql" else "JSON"
    stmts = []
    if "citations" not in existing:
        default = "'[]'::jsonb" if dialect == "postgresql" else "'[]'"
        stmts.append(f"ALTER TABLE conversation_history ADD COLUMN citations {col_type} DEFAULT {default}")
    if "suggested_questions" not in existing:
        default = "'[]'::jsonb" if dialect == "postgresql" else "'[]'"
        stmts.append(f"ALTER TABLE conversation_history ADD COLUMN suggested_questions {col_type} DEFAULT {default}")
    if "turn_metadata" not in existing:
        default = "'{}'::jsonb" if dialect == "postgresql" else "'{}'"
        stmts.append(f"ALTER TABLE conversation_history ADD COLUMN turn_metadata {col_type} DEFAULT {default}")
    if stmts:
        with engine.begin() as conn:
            for sql in stmts:
                conn.execute(text(sql))


class ChatSession(BaseModel):
    session_id: str
    title: str
"""Canonical V1 REST API routes for conversations, messages, and feedback."""

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Header, HTTPException, Query, Response
from pydantic import BaseModel, Field

from config.common_settings import CommonConfig
from conversation.v2_repository import ConversationV2Repository
from utils.logging_util import logger

router = APIRouter(prefix="/v1", tags=["conversations-v1"])
base_config = CommonConfig()


def _require_user_id(x_user_id: Optional[str]) -> str:
    if not x_user_id or not x_user_id.strip():
        raise HTTPException(status_code=401, detail="Missing X-User-Id header")
    return x_user_id.strip()


def _get_repo() -> ConversationV2Repository:
    return ConversationV2Repository(base_config.get_db_manager())


class CreateConversationRequest(BaseModel):
    title: Optional[str] = Field(default=None, max_length=255)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class UpdateConversationRequest(BaseModel):
    title: Optional[str] = Field(default=None, max_length=255)
    is_pinned: Optional[bool] = None
    status: Optional[str] = None


class FeedbackRequest(BaseModel):
    liked: bool
    reason: Optional[str] = Field(default=None, max_length=500)


class ConversationListResponse(BaseModel):
    items: List[Dict[str, Any]]
    limit: int
    offset: int


class MessageListResponse(BaseModel):
    conversation_id: str
    messages: List[Dict[str, Any]]
    has_more: bool


@router.post("/conversations", status_code=201)
def create_conversation(
    body: CreateConversationRequest = CreateConversationRequest(),
    x_user_id: Optional[str] = Header(default=None),
):
    user_id = _require_user_id(x_user_id)
    try:
        return _get_repo().create_conversation(
            user_id=user_id,
            title=body.title,
            metadata=body.metadata,
        )
    except Exception as exc:
        logger.error(f"Failed to create conversation: {exc}")
        raise HTTPException(status_code=503, detail="Database unavailable")


@router.get("/conversations", response_model=ConversationListResponse)
def list_conversations(
    status: str = Query(default="active"),
    limit: int = Query(default=30, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    x_user_id: Optional[str] = Header(default=None),
):
    user_id = _require_user_id(x_user_id)
    try:
        items = _get_repo().list_conversations(
            user_id=user_id,
            status=status,
            limit=limit,
            offset=offset,
        )
        return ConversationListResponse(items=items, limit=limit, offset=offset)
    except Exception as exc:
        logger.error(f"Failed to list conversations: {exc}")
        raise HTTPException(status_code=503, detail="Database unavailable")


@router.patch("/conversations/{conversation_id}")
def update_conversation(
    conversation_id: str,
    body: UpdateConversationRequest,
    x_user_id: Optional[str] = Header(default=None),
):
    user_id = _require_user_id(x_user_id)
    try:
        updated = _get_repo().update_conversation(
            user_id=user_id,
            conversation_id=conversation_id,
            title=body.title,
            is_pinned=body.is_pinned,
            status=body.status,
        )
    except Exception as exc:
        logger.error(f"Failed to update conversation {conversation_id}: {exc}")
        raise HTTPException(status_code=503, detail="Database unavailable")
    if not updated:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return updated


@router.delete("/conversations/{conversation_id}", status_code=204)
def delete_conversation(
    conversation_id: str,
    x_user_id: Optional[str] = Header(default=None),
):
    user_id = _require_user_id(x_user_id)
    try:
        deleted = _get_repo().soft_delete_conversation(user_id=user_id, conversation_id=conversation_id)
    except Exception as exc:
        logger.error(f"Failed to delete conversation {conversation_id}: {exc}")
        raise HTTPException(status_code=503, detail="Database unavailable")
    if not deleted:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return Response(status_code=204)


@router.get("/conversations/{conversation_id}/messages", response_model=MessageListResponse)
def get_conversation_messages(
    conversation_id: str,
    limit: int = Query(default=50, ge=1, le=200),
    before: Optional[str] = Query(default=None),
    x_user_id: Optional[str] = Header(default=None),
):
    user_id = _require_user_id(x_user_id)
    try:
        repo = _get_repo()
        conv = repo.get_conversation(user_id=user_id, conversation_id=conversation_id)
        if not conv:
            raise HTTPException(status_code=404, detail="Conversation not found")
        messages, has_more = repo.get_messages(
            user_id=user_id,
            conversation_id=conversation_id,
            limit=limit,
            before_id=before,
        )
        return MessageListResponse(
            conversation_id=conversation_id,
            messages=messages,
            has_more=has_more,
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.error(f"Failed to fetch messages for {conversation_id}: {exc}")
        raise HTTPException(status_code=503, detail="Database unavailable")


@router.post("/messages/{message_id}/feedback")
def submit_message_feedback(
    message_id: str,
    body: FeedbackRequest,
    x_user_id: Optional[str] = Header(default=None),
):
    user_id = _require_user_id(x_user_id)
    try:
        updated = _get_repo().update_message_feedback(
            user_id=user_id,
            message_id=message_id,
            liked=body.liked,
            reason=body.reason,
        )
    except Exception as exc:
        logger.error(f"Failed to submit feedback for {message_id}: {exc}")
        raise HTTPException(status_code=503, detail="Database unavailable")
    if not updated:
        raise HTTPException(status_code=404, detail="Message not found")
    return updated

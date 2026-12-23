from pydantic import BaseModel, Field, field_validator
from typing import List, Optional, Dict, Any

from config.common_settings import CommonConfig
from conversation import ChatSession
from fastapi import APIRouter, Depends, HTTPException, Query, Body, Header
from api.auth import AuthUser, get_current_user
from conversation.conversation_history_helper import ConversationHistoryHelper
import traceback

from conversation.repositories import ConversationHistoryRepository
from utils.logging_util import logger  # Using the existing logger from the codebase

router = APIRouter(tags=["chat-history"])
base_config = CommonConfig()


def _enforce_history_owner(path_user_id: str, user: AuthUser, x_user_id: Optional[str] = None) -> None:
    if user.auth_mode == "oidc":
        if user.user_id != path_user_id:
            raise HTTPException(status_code=403, detail="Forbidden: user_id mismatch")
        return
    if x_user_id and x_user_id != path_user_id:
        raise HTTPException(status_code=403, detail="Forbidden: user_id mismatch")


# Existing response model
class ChatSessionResponse(BaseModel):
    user_id: str
    sessions: List[ChatSession]


class Citation(BaseModel):
    marker: int = 1
    doc_id: Optional[str] = ""
    chunk_id: Optional[str] = ""
    title: Optional[str] = ""
    source: str
    url: Optional[str] = None
    source_type: Optional[str] = None
    content_type: Optional[str] = None
    sensitivity: Optional[str] = None
    page_no: Optional[int] = None
    heading_path: List[str] = Field(default_factory=list)
    snippet: Optional[str] = ""
    score: Optional[float] = None
    last_validated: Optional[str] = None

    @field_validator("heading_path", mode="before")
    @classmethod
    def _coerce_heading_path(cls, value: Any) -> List[str]:
        if value is None or value == "":
            return []
        if isinstance(value, str):
            return [value]
        return list(value)


# New response models for session history
class ConversationMessage(BaseModel):
    request_id: str
    session_id: str
    user_input: str
    response: str
    citations: List[Citation] = Field(default_factory=list)
    suggested_questions: List[str] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)
    liked: Optional[bool] = None



class SessionHistoryResponse(BaseModel):
    user_id: str
    session_id: str
    messages: List[ConversationMessage]


# New model for like/unlike request
class LikeRequest(BaseModel):
    liked: bool


# Existing endpoint
@router.get("/histories/{user_id}", response_model=ChatSessionResponse)
def get_chat_histories(
    user_id: str,
    x_user_id: Optional[str] = Header(default=None),
    user: AuthUser = Depends(get_current_user),
):
    _enforce_history_owner(user_id, user, x_user_id)
    try:
        helper = ConversationHistoryHelper(ConversationHistoryRepository(base_config.get_db_manager()))
        sessions = helper.get_session_list(user_id)
        return ChatSessionResponse(
            user_id=user_id,
            sessions=sessions
        )
    except Exception as e:
        logger.error(f"Error getting chat histories: {str(e)}\nStacktrace:\n{traceback.format_exc()}")
        raise HTTPException(status_code=500, detail=str(e))


# New endpoint for session history
@router.get("/histories/{user_id}/{session_id}", response_model=SessionHistoryResponse)
def get_session_history(
        user_id: str,
        session_id: str,
        limit: int = Query(default=10, gt=0),
        x_user_id: Optional[str] = Header(default=None),
        user: AuthUser = Depends(get_current_user),
):
    _enforce_history_owner(user_id, user, x_user_id)
    try:
        helper = ConversationHistoryHelper(ConversationHistoryRepository(base_config.get_db_manager()))
        histories = helper.get_conversation_history(user_id, session_id, limit)
        messages = [
            ConversationMessage(
                request_id=msg.request_id,
                user_input=msg.user_input,
                session_id=msg.session_id,
                response=msg.response,
                citations=msg.citations or [],
                suggested_questions=msg.suggested_questions or [],
                metadata=msg.turn_metadata or {},
                liked=msg.liked
            ) for msg in histories
        ]

        return SessionHistoryResponse(
            user_id=user_id,
            session_id=session_id,
            messages=messages
        )
    except Exception as e:
        logger.error(f"Error getting session history: {str(e)}\nStacktrace:\n{traceback.format_exc()}")
        raise HTTPException(
            status_code=500,
            detail={
                "error_message": str(e),
                "error_code": "INTERNAL_SERVER_ERROR"
            }
        )


# New endpoint for like/unlike
@router.patch("/histories/{user_id}/{session_id}/{request_id}/like", response_model=ConversationMessage)
def update_message_like(
        user_id: str,
        session_id: str,
        request_id: str,
        like_request: LikeRequest = Body(...),
        x_user_id: Optional[str] = Header(default=None),
        user: AuthUser = Depends(get_current_user),
):
    _enforce_history_owner(user_id, user, x_user_id)
    try:
        helper = ConversationHistoryHelper(ConversationHistoryRepository(base_config.get_db_manager()))
        updated_message = helper.update_message_like(
            user_id=user_id,
            session_id=session_id,
            request_id=request_id,
            liked=like_request.liked
        )

        if not updated_message:
            raise HTTPException(
                status_code=404,
                detail={
                    "error_message": "Message not found",
                    "error_code": "NOT_FOUND"
                }
            )

        # Feature-flagged, non-blocking export to Langfuse (no-op unless LANGFUSE_FLYWHEEL_ENABLED=true)
        try:
            from observability.feedback_flywheel import record_feedback

            record_feedback(
                request_id=updated_message.request_id,
                session_id=updated_message.session_id,
                query=updated_message.user_input or "",
                liked=bool(updated_message.liked),
                user_role=getattr(user, "role", None),
            )
        except Exception as fw_exc:
            logger.warning(f"Flywheel feedback hook skipped: {fw_exc}")

        return ConversationMessage(
            request_id=updated_message.request_id,
            user_input=updated_message.user_input,
            response=updated_message.response,
            liked=updated_message.liked,
            session_id=updated_message.session_id

        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error updating message like status: {str(e)}\nStacktrace:\n{traceback.format_exc()}")
        raise HTTPException(
            status_code=500,
            detail={
                "error_message": str(e),
                "error_code": "INTERNAL_SERVER_ERROR"
            }
        )


# Add new endpoint for session deletion
@router.delete("/histories/{user_id}/{session_id}")
def delete_session(
        user_id: str,
        session_id: str,
        x_user_id: Optional[str] = Header(default=None),
        user: AuthUser = Depends(get_current_user),
):
    _enforce_history_owner(user_id, user, x_user_id)
    try:
        helper = ConversationHistoryHelper(ConversationHistoryRepository(base_config.get_db_manager()))
        success = helper.delete_session(user_id, session_id)

        if not success:
            raise HTTPException(
                status_code=404,
                detail={
                    "error_message": "Session not found",
                    "error_code": "NOT_FOUND"
                }
            )

        return {"message": "Session deleted successfully"}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error deleting session: {str(e)}\nStacktrace:\n{traceback.format_exc()}")
        raise HTTPException(
            status_code=500,
            detail={
                "error_message": str(e),
                "error_code": "INTERNAL_SERVER_ERROR"
            }
        )

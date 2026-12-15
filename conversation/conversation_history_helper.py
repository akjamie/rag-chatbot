from datetime import datetime, UTC
from typing import List, Optional, Dict, Any
import traceback


def _to_json_safe(value: Any) -> Any:
    """Recursively convert LangChain Documents and other non-JSON objects into JSON-safe structures."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): _to_json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_to_json_safe(v) for v in value]
    if hasattr(value, "page_content") and hasattr(value, "metadata"):
        return {
            "page_content": value.page_content,
            "metadata": _to_json_safe(value.metadata),
        }
    if hasattr(value, "model_dump"):
        return _to_json_safe(value.model_dump())
    if hasattr(value, "dict"):
        return _to_json_safe(value.dict())
    return str(value)

from conversation import ConversationHistory, ChatSession
from conversation.repositories import ConversationHistoryRepository
from utils.id_util import get_id
from utils.logging_util import logger


class ConversationHistoryHelper:
    def __init__(self, repository: ConversationHistoryRepository):
        self.repository = repository
        self.logger = logger
        
    def save_conversation(self, 
                         user_id: str, 
                         session_id: str,
                         request_id: str,
                         user_input: str,
                         response: str,
                         citations: Optional[List[Dict[str, Any]]] = None,
                         suggested_questions: Optional[List[str]] = None,
                         turn_metadata: Optional[Dict[str, Any]] = None) -> ConversationHistory:
        conversation = ConversationHistory(
            id=get_id(),
            user_id=user_id,
            session_id=session_id,
            request_id=request_id,
            user_input=user_input,
            response=response,
            citations=_to_json_safe(citations) if citations is not None else [],
            suggested_questions=_to_json_safe(suggested_questions) if suggested_questions is not None else [],
            turn_metadata=_to_json_safe(turn_metadata) if turn_metadata is not None else {},
            created_at=datetime.now(UTC),
            modified_at=datetime.now(UTC),
            created_by=user_id,
            modified_by=user_id
        )
        return self.repository.save(conversation)
        
    def get_conversation_history(self, user_id: str, session_id: str, limit: int = 5):
        return self.repository.find_by_session(user_id, session_id, limit) 
    


    # Add this method to the existing ConversationHistoryHelper class
    def get_session_list(self, user_id: str) -> List[ChatSession]:
        return self.repository.get_session_list(user_id)

    def update_message_like(self, 
                           user_id: str, 
                           session_id: str, 
                           request_id: str,
                           liked: bool) -> Optional[ConversationHistory]:
        """Update the liked status of a specific message"""
        try:
            return self.repository.update_message_like(
                user_id=user_id,
                session_id=session_id,
                request_id=request_id,
                liked=liked
            )
        except Exception as e:
            self.logger.error(f"Error updating message like status: {str(e)}\nStacktrace:\n{traceback.format_exc()}")
            raise

    def delete_session(self, user_id: str, session_id: str) -> bool:
        """Mark a session as deleted"""
        try:
            return self.repository.delete_session(user_id, session_id)
        except Exception as e:
            self.logger.error(f"Error deleting session: {str(e)}\nStacktrace:\n{traceback.format_exc()}")
            raise
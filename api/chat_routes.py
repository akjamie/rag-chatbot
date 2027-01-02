import threading
import traceback
from typing import Any, Dict, List, Literal, Optional

from fastapi import APIRouter, Depends, Header, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from starlette.responses import JSONResponse

from api.auth import AuthUser, get_current_user
from config.common_settings import CommonConfig
from handler.generic_query_handler import QueryHandler
from utils.id_util import get_id, new_request_id, new_session_id
from utils.logging_util import logger

router = APIRouter(tags=['chat'])
base_config = CommonConfig()
_handler_lock = threading.Lock()
_cached_handler: Optional[QueryHandler] = None


def _get_query_handler(vector_store: Any = None) -> QueryHandler:
    """Reuse a shared QueryHandler instance so prompts, tracer, and LangGraph state persist."""
    global _cached_handler
    if _cached_handler is not None and (vector_store is None or _cached_handler.vector_store is vector_store):
        return _cached_handler
    with _handler_lock:
        if _cached_handler is None or (vector_store is not None and _cached_handler.vector_store is not vector_store):
            _cached_handler = QueryHandler(
                llm=base_config.get_model("chatllm"),
                vector_store=vector_store,
                config=base_config,
            )
        return _cached_handler


class UserPreferences(BaseModel):
    style: Literal["auto", "concise", "detailed", "executive"] = "auto"
    language: Literal["auto", "en", "zh-CN"] = "auto"
    format: Literal["auto", "bullets", "table", "steps"] = "auto"


class QueryRequest(BaseModel):
    user_input: str
    debug: bool = False
    preferences: Optional[UserPreferences] = None
    attachment_ids: List[str] = Field(default_factory=list)


class QueryResponse(BaseModel):
    data: Dict[str, Any]
    user_input: str


@router.post("/completion", response_model=QueryResponse)
@router.post("/api/chat/query", response_model=QueryResponse)
async def process_query(
        request: QueryRequest,
        user: AuthUser = Depends(get_current_user),
        x_session_id: str = Header(default=None),
        x_request_id: str = Header(default=None),
):
    logger.info(f"Received query: {request.user_input}")
    x_user_id = user.user_id
    session_id = x_session_id or new_session_id()
    request_id = x_request_id or new_request_id()

    try:
        query_handler = _get_query_handler(vector_store=base_config.get_vector_store())
        result = await query_handler.handle_async(
            user_input=request.user_input,
            user_id=x_user_id,
            session_id=session_id,
            request_id=request_id,
            user_context=user.to_user_context(),
        )

        result_data = result.to_dict() if hasattr(result, "to_dict") else result
        return JSONResponse(content=QueryResponse(
            data=result_data,
            user_input=request.user_input
        ).model_dump(), headers={"X-User-Id": x_user_id or "", "X-Session-Id": session_id, "X-Request-Id": request_id})

    except ValueError as e:
        logger.error(traceback.format_exc())
        return JSONResponse(
            content={
                "error_message": str(e),
                "error_code": "BAD_REQUEST"
            },
            status_code=400, headers={"X-User-Id": x_user_id or "", "X-Session-Id": session_id, "X-Request-Id": request_id}
        )
    except Exception as e:
        logger.error(traceback.format_exc())
        return JSONResponse(
            content={
                "error_message": str(e),
                "error_code": "INTERNAL_SERVER_ERROR"
            },
            status_code=500,
            headers={"X-User-Id": x_user_id or "", "X-Session-Id": session_id, "X-Request-Id": request_id}
        )


@router.post("/stream")
async def stream_query(
        request: QueryRequest,
        raw_request: Request,
        user: AuthUser = Depends(get_current_user),
        x_session_id: str = Header(default=None),
        x_request_id: str = Header(default=None),
        idempotency_key: str = Header(default=None),
):
    """Stream typed chat completion SSE responses"""
    logger.info(f"Received streaming query: {request.user_input}")
    x_user_id = user.user_id
    session_id = x_session_id or new_session_id()
    request_id = x_request_id or new_request_id()

    try:
        effective_query = request.user_input
        user_ctx = user.to_user_context()
        if request.attachment_ids or session_id:
            from api.attachment_routes import _attachments_feature_enabled
            from handler.agent.adaptive_router import resolve_attachment_route
            from services.attachment_repo import AttachmentRepository
            from sqlalchemy.orm import sessionmaker

            if _attachments_feature_enabled():
                try:
                    db_mgr = base_config.get_db_manager()
                    repo = AttachmentRepository(sessionmaker(bind=db_mgr.engine))
                    not_ready = repo.find_not_ready_ids(session_id, list(request.attachment_ids or []))
                    if not_ready:
                        return JSONResponse(
                            content={
                                "error_message": "One or more attachments are still being processed.",
                                "error_code": "ATTACHMENT_NOT_READY",
                                "attachment_ids": not_ready,
                            },
                            status_code=409,
                            headers={"X-User-Id": x_user_id or "", "X-Session-Id": session_id, "X-Request-Id": request_id},
                        )
                    active_atts = repo.list_active_attachments(session_id)
                    route_decision = resolve_attachment_route(
                        user_input=request.user_input,
                        request_attachment_ids=list(request.attachment_ids or []),
                        active_session_attachments=active_atts,
                    )
                    if route_decision["mode"] != "legacy":
                        user_ctx["attachment_route"] = route_decision
                        user_ctx["conversation_id"] = session_id
                        if route_decision["mode"] == "hybrid":
                            effective_query = route_decision["retrieval_query"]
                except Exception as att_exc:
                    logger.warning(f"Attachment gate skipped due to error: {att_exc}")

        try:
            vector_store = base_config.get_vector_store()
        except Exception as vs_exc:
            logger.warning(f"Vector store unavailable at stream start (lazy fallback): {vs_exc}")
            vector_store = None

        query_handler = _get_query_handler(vector_store=vector_store)

        # Enterprise-proxy-safe SSE headers: disable Nginx/WAF buffering so tokens flush immediately.
        response_headers = {
            "X-User-Id": x_user_id or "",
            "X-Session-Id": session_id,
            "X-Conversation-Id": session_id,
            "X-Request-Id": request_id,
            "X-Accel-Buffering": "no",
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
        }
        if idempotency_key:
            response_headers["Idempotency-Key"] = idempotency_key

        return StreamingResponse(
            query_handler.handle_stream(
                user_input=effective_query,
                user_id=x_user_id,
                session_id=session_id,
                request_id=request_id,
                is_disconnected=raw_request.is_disconnected,
                debug=bool(request.debug) and (user.role == "admin"),
                preferences=request.preferences.model_dump() if request.preferences else None,
                user_context=user_ctx,
            ),
            media_type='text/event-stream',
            headers=response_headers,
        )

    except ValueError as e:
        logger.error(traceback.format_exc())
        return JSONResponse(
            content={
                "error_message": str(e),
                "error_code": "BAD_REQUEST"
            },
            status_code=400,
            headers={"X-User-Id": x_user_id or "", "X-Session-Id": session_id, "X-Request-Id": request_id}
        )
    except Exception as e:
        logger.error(traceback.format_exc())
        return JSONResponse(
            content={
                "error_message": str(e),
                "error_code": "INTERNAL_SERVER_ERROR"
            },
            status_code=500,
            headers={"X-User-Id": x_user_id or "", "X-Session-Id": session_id, "X-Request-Id": request_id}
        )


if __name__ == "__main__":
    base_config.setup_proxy()

    from langchain_core.globals import set_debug

    set_debug(True)
    query_handler = QueryHandler(
        llm=base_config.get_model("chatllm"),
        vector_store=base_config.get_vector_store(),
        config=base_config
    )
    response = query_handler.handle(user_input="What is the capital of France?", user_id="test", session_id="test",
                                    request_id=get_id())
    print(response)

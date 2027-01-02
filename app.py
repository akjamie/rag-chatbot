from contextlib import asynccontextmanager
import asyncio
import os
import time

from fastapi import Depends, FastAPI, Request
from langchain_core.globals import set_debug
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.middleware.cors import CORSMiddleware

from api.auth import get_auth_config, get_current_user
from api.attachment_routes import router as attachment_router
from api.chat_history_routes import router as chat_history_router
from api.chat_routes import router as chat_router
from api.conversations_v1_routes import router as conversations_v1_router
from config.common_settings import CommonConfig
from utils.async_mdc import setup_mdc
from utils.id_util import new_request_id, new_session_id
from utils.logging_util import logger, set_context, clear_context

# Global config instance
base_config = CommonConfig()


class LoggingContextMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        start_time = time.time()
        
        # Get user_id from headers (required)
        user_id = request.headers.get('X-User-Id', 'unknown')
        
        # Get optional session_id and request_id from headers
        session_id = request.headers.get('X-Session-Id')
        request_id = request.headers.get('X-Request-Id')
        
        # Check if this is a chat request (completion, streaming, or query)
        is_chat_request = request.url.path.endswith(('chat/completion', 'chat/stream', 'api/chat/query'))
        
        # Generate session_id if missing or empty for chat requests
        if (not session_id or session_id.strip() == "") and is_chat_request:
            session_id = new_session_id()
            # Remove existing empty header if present
            request.headers._list = [(k, v) for k, v in request.headers._list if k != b'x-session-id']
            # Add new header
            request.headers._list.append(
                (b'x-session-id', session_id.encode())
            )
            logger.debug(f"Generated new session_id: {session_id}")
        
        # Generate request_id if missing or empty for chat requests
        if (not request_id or request_id.strip() == "") and is_chat_request:
            request_id = new_request_id()
            # Remove existing empty header if present
            request.headers._list = [(k, v) for k, v in request.headers._list if k != b'x-request-id']
            # Add new header
            request.headers._list.append(
                (b'x-request-id', request_id.encode())
            )
            logger.debug(f"Generated new request_id: {request_id}")
        
        # Update the headers scope for ASGI
        request.scope['headers'] = request.headers._list

        # Set context using keyword arguments
        set_context(
            user_id=user_id,
            session_id=session_id,
            request_id=request_id,
            request_path=request.url.path,
            request_method=request.method,
            start_time=start_time
        )

        try:
            response = await call_next(request)
            # Prefer verified auth user_id attached to request.state if available
            verified_user_id = getattr(request.state, 'user_id', None) or user_id
            # Add IDs to response headers only if they exist
            if session_id:
                response.headers['X-Session-Id'] = session_id
            if request_id:
                response.headers['X-Request-Id'] = request_id
            if verified_user_id:
                response.headers['X-User-Id'] = verified_user_id
            # Merge timing information without wiping existing request context
            request_time = time.time() - start_time
            set_context(user_id=verified_user_id, request_time_ms=int(request_time * 1000))
            logger.info(f"Request completed in {request_time:.2f}s")
            return response
        finally:
            clear_context()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifecycle manager for FastAPI application"""
    embedding_job = None
    try:
        # Startup
        logger.info("Initializing application...")

        # Initialize config, MDC, and proxy
        setup_mdc()
        proxy_result = await base_config.asetup_proxy()
        logger.info(f"Proxy setup {'enabled' if proxy_result else 'disabled'}")

        # Initialize other components (make this non-blocking)
        router_cfg = base_config.get_router_config()
        if router_cfg.get("enabled") and router_cfg.get("type") == "laya":
            from utils.laya_router import get_shared_laya_router

            get_shared_laya_router(
                model=router_cfg["model"],
                revision=router_cfg.get("revision"),
                greeting_threshold=router_cfg["greeting_threshold"],
                mode=router_cfg.get("mode", "shadow"),
                preload=False,
            ).warmup_background()

        # Startup vision probe (only runs when features.attachments_enabled=true)
        env_att_flag = os.getenv("FEATURES_ATTACHMENTS_ENABLED")
        if env_att_flag is not None:
            attachments_enabled = env_att_flag.strip().lower() in {"1", "true", "yes", "on"}
        else:
            attachments_enabled = bool(base_config.get_query_config("features.attachments_enabled", False))
        if attachments_enabled:
            from services.vision_probe import run_startup_vision_probe

            vision_model = base_config.get_model("vision") if hasattr(base_config, "get_model") else None
            if vision_model is None:
                vision_model = base_config.get_model("chatllm")
            run_startup_vision_probe(model=vision_model, attachments_enabled=True)

        # Daily retention & dead-session cleanup reaper (APScheduler)
        retention_scheduler = None
        try:
            from apscheduler.schedulers.background import BackgroundScheduler
            from sqlalchemy.orm import sessionmaker
            from services.attachment_storage import AttachmentStorage
            from services.retention_cleanup import run_retention_cleanup

            def _daily_reaper_job():
                db_mgr = base_config.get_db_manager()
                storage = AttachmentStorage()
                SessionLocal = sessionmaker(bind=db_mgr.engine)
                dry_run = os.getenv("RETENTION_REAPER_DRY_RUN", "false").strip().lower() in {"1", "true", "yes"}
                inactive_days = int(os.getenv("CONVERSATIONS_INACTIVE_RETENTION_DAYS", "30"))
                grace_days = int(os.getenv("CONVERSATIONS_PURGE_GRACE_DAYS", "7"))
                with SessionLocal() as db:
                    summary = run_retention_cleanup(
                        db,
                        delete_object_fn=storage.delete_object,
                        purge_grace_days=grace_days,
                        inactive_retention_days=inactive_days,
                        dry_run=dry_run,
                    )
                    logger.info(f"Retention reaper completed (dry_run={dry_run}): {summary}")

            retention_scheduler = BackgroundScheduler()
            retention_scheduler.add_job(_daily_reaper_job, "interval", hours=24, id="retention_reaper")
            retention_scheduler.start()
        except Exception as sched_exc:
            logger.warning(f"Retention reaper scheduler not started: {sched_exc}")

        logger.info("Application startup completed")

        # Important: yield here to let FastAPI take control
        yield

    except Exception as e:
        logger.error(f"Startup error: {str(e)}")
        raise
    finally:
        # Shutdown
        try:
            if retention_scheduler:
                retention_scheduler.shutdown(wait=False)
        except Exception:
            pass
        try:
            from utils.laya_router import stop_all_warmups

            stop_all_warmups()
        except Exception:
            pass
        if embedding_job and embedding_job.scheduler:
            embedding_job.scheduler.shutdown()
        logger.info("Shutting down application...")


app = FastAPI(lifespan=lifespan)
app.add_middleware(LoggingContextMiddleware)

# Add CORS middleware with env-driven origin allowlist (never combine "*" with credentials)
_raw_cors = os.getenv(
    "CORS_ALLOWED_ORIGINS",
    "http://localhost:3000,http://localhost:5173,http://127.0.0.1:3000,http://127.0.0.1:5173",
)
_cors_origins = [origin.strip() for origin in _raw_cors.split(",") if origin.strip()]
_allow_credentials = "*" not in _cors_origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins or ["http://localhost:3000"],
    allow_credentials=_allow_credentials,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS", "PATCH"],
    allow_headers=["*"],
    expose_headers=["X-Session-Id", "X-Conversation-Id", "X-Request-Id", "X-Run-Id", "X-User-Id", "Idempotency-Key"],
)

app.include_router(chat_history_router, prefix="/chat", dependencies=[Depends(get_current_user)])
app.include_router(chat_router, prefix="/chat", dependencies=[Depends(get_current_user)])
app.include_router(conversations_v1_router, dependencies=[Depends(get_current_user)])
app.include_router(attachment_router, dependencies=[Depends(get_current_user)])


@app.get("/auth/config")
def auth_config():
    return get_auth_config()


@app.get("/auth/me")
def auth_me(user=Depends(get_current_user)):
    return {
        "user_id": user.user_id,
        "name": user.name or user.user_id,
        "email": user.email,
        "role": user.role,
        "auth_mode": user.auth_mode,
        "groups": list(user.groups),
        "tenant_id": user.tenant_id,
    }


@app.get("/health")
def health():
    from services.vision_probe import get_attachment_feature_state
    from utils.laya_router import get_all_router_metrics

    router_cfg = base_config.get_router_config()
    return {
        "status": "ok",
        "router": {
            "enabled": router_cfg.get("enabled", False),
            "mode": router_cfg.get("mode", "shadow"),
            "instances": get_all_router_metrics(),
        },
        "attachments": get_attachment_feature_state().to_health_dict(),
    }


if __name__ == "__main__":
    # set_debug(True)
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)

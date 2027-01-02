import os
import re
import time
import traceback
import json
import asyncio
from contextvars import ContextVar
from typing import Dict, Any, Optional, Callable, Awaitable

from pydantic import BaseModel

from conversation.conversation_history_helper import ConversationHistoryHelper
from conversation.repositories import ConversationHistoryRepository
from handler.agent.react_agent import ReActAgent, QueryResponse
from handler.trace import (
    build_trace_frame,
    emit_trace,
    elapsed_ms,
    reset_trace_context,
    set_trace_context,
)
from observability.otel_tracer import RAGTracer, trace_id_for_request
from utils.id_util import get_id
from utils.logging_util import logger
from utils.llm_content import extract_text_content
from utils.laya_router import LayaSystem1Router, get_shared_laya_router

_router_trace_meta: ContextVar[Optional[Dict[str, Any]]] = ContextVar("_router_trace_meta", default=None)
from utils.prompt_loader import load_txt_prompt

# Get absolute path to the project root
CURRENT_FILE_PATH = os.path.abspath(__file__)
PROJECT_ROOT = os.path.dirname(os.path.dirname(CURRENT_FILE_PATH))


class QueryError(BaseModel):
    status: str = "error"
    error_message: str
    user_input: str
    error_code: str


class QueryHandler:
    def __init__(self, llm, vector_store, config):
        self.config = config
        self.llm = llm
        self.vector_store = vector_store
        self.logger = logger
        self.conversation_helper = ConversationHistoryHelper(
            ConversationHistoryRepository(self.config.get_db_manager()))
        self.tracer = RAGTracer.from_config(self.config)

        # Use absolute path for loading prompts
        prompt_path = os.path.join(PROJECT_ROOT, "handler", "prompts", "semantic_route.txt")
        self.semantic_router_prompt = load_txt_prompt(
            prompt_path,
            input_variables=["user_input"]
        )

    def handle(self, user_input: str, user_id: str, session_id: str, request_id: str) -> Dict[str, Any]:
        """Main handler for processing user queries"""
        self.logger.info(f"Handling user query, request_id:{request_id}, user_input:{user_id}")

        # First, route the query
        route = self._normalize_route(self._route_query(user_input, user_id, session_id, request_id))
        self.logger.info(f"Query routed to {route}, request_id:{request_id}, user_input:{user_id}")

        # Process based on routing result, curretly we only support greeting and domain query, in the future we will support more types if any.
        if route == "GREETING":
            return self._handle_greeting(user_input, user_id, session_id, request_id)
        elif route == "DOMAIN_QUERY":
            return self._process_domain_query(user_input, user_id, session_id, request_id)
        else:  # UNKNOWN
            return self._process_domain_query(user_input, user_id, session_id, request_id)

    def _debug_trace_enabled(self) -> bool:
        """Server-side fail-closed gate for trace emission."""
        config = getattr(self, "config", None)
        if config is None:
            return False
        try:
            return bool(config.get_query_config("features.debug_trace_enabled", False))
        except Exception:
            return False

    def _trace_model_name(self) -> Optional[str]:
        llm = getattr(self, "llm", None)
        for attr in ("model_name", "model"):
            value = getattr(llm, attr, None)
            if isinstance(value, str) and value:
                return value
        return None

    @staticmethod
    def _trace_output_summary(value: Any) -> Any:
        if isinstance(value, dict):
            return value
        if hasattr(value, "to_dict"):
            try:
                return value.to_dict()
            except Exception:
                pass
        return {"result": str(value)}

    async def _run_with_trace(self, node: str, awaitable_factory: Callable[[], Awaitable[Any]], *, trace_input: Any):
        """Await a coroutine while emitting start/end/error trace frames."""
        model = self._trace_model_name() if node in ("router", "llm") else None
        router_meta: Optional[Dict[str, Any]] = {"model": None, "confidence": None} if node == "router" else None
        meta_token = _router_trace_meta.set(router_meta) if router_meta is not None else None
        start = time.perf_counter()
        emit_trace(node, "start", model=model, input=trace_input)
        try:
            result = await awaitable_factory()
        except Exception as exc:
            if meta_token is not None:
                _router_trace_meta.reset(meta_token)
            emit_trace(
                node,
                "error",
                model=model,
                output={"error_type": type(exc).__name__, "error_message": str(exc)},
                duration_ms=elapsed_ms(start),
            )
            raise
        if meta_token is not None:
            _router_trace_meta.reset(meta_token)
        resolved_model = (router_meta.get("model") if router_meta else None) or model
        resolved_conf = router_meta.get("confidence") if router_meta else None
        emit_trace(
            node,
            "end",
            model=resolved_model if node == "router" else model,
            output=(
                {"result": result, "confidence": resolved_conf}
                if node == "router" and resolved_conf is not None
                else self._trace_output_summary(result)
            ),
            duration_ms=elapsed_ms(start),
        )
        return result

    async def handle_async(
        self,
        user_input: str,
        user_id: str,
        session_id: str,
        request_id: str,
        persist: bool = True,
        trace_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
        trace_id: Optional[str] = None,
        token_callback: Optional[Callable[[str], None]] = None,
        status_callback: Optional[Callable[[Dict[str, str]], None]] = None,
        preferences: Optional[Dict[str, Any]] = None,
        user_context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Async handler for FastAPI endpoints (offloads sync LLM/DB calls to threadpool)."""
        self.logger.info(f"Handling async user query, request_id:{request_id}, user_id:{user_id}")
        tracer = getattr(self, "tracer", None) or RAGTracer(providers=["none"])
        trace_tokens = None
        if trace_callback is not None:
            trace_tokens = set_trace_context(
                trace_callback, trace_id or request_id or get_id(), request_id
            )
        try:
            async def _route():
                with tracer.trace_span(
                    "route",
                    {
                        "user_id": user_id,
                        "session_id": session_id or "",
                        "request_id": request_id or "",
                        "langfuse.observation.input": user_input,
                    },
                ) as route_span:
                    res = await asyncio.to_thread(self._route_query, user_input, user_id, session_id, request_id)
                    route_span.set_output(str(res))
                    return res

            raw_route = await self._run_with_trace(
                "router", _route, trace_input={"user_input": user_input}
            )
            route = self._normalize_route(raw_route)
            if route == "GREETING":
                async def _greet():
                    return await asyncio.to_thread(
                        self._handle_greeting, user_input, user_id, session_id, request_id
                    )

                return await self._run_with_trace(
                    "llm", _greet, trace_input={"user_input": user_input, "route": route}
                )
            async def _domain():
                with tracer.trace_span(
                    "generate",
                    {
                        "route": route,
                        "request_id": request_id or "",
                        "langfuse.observation.input": user_input,
                        "gen_ai.request.model": self._trace_model_name() or "unknown",
                    },
                ) as gen_span:
                    domain_kwargs: Dict[str, Any] = {"persist": persist}
                    if token_callback is not None:
                        domain_kwargs["token_callback"] = token_callback
                    if status_callback is not None:
                        domain_kwargs["status_callback"] = status_callback
                    if preferences is not None:
                        domain_kwargs["preferences"] = preferences
                    if user_context is not None:
                        domain_kwargs["user_context"] = user_context
                    res = await self._process_domain_query_async(
                        user_input, user_id, session_id, request_id, **domain_kwargs
                    )
                    res_dict = res.to_dict() if hasattr(res, "to_dict") else res
                    if isinstance(res_dict, dict):
                        gen_span.set_output(res_dict.get("answer", ""))
                        gen_span.set_attribute("rag.citations.count", len(res_dict.get("citations") or []))
                        gen_span.set_attribute("rag.suggested_questions.count", len(res_dict.get("suggested_questions") or []))
                    return res

            return await self._run_with_trace(
                "llm", _domain, trace_input={"user_input": user_input, "route": route}
            )
        finally:
            if trace_tokens is not None:
                reset_trace_context(trace_tokens)

    @staticmethod
    def _format_sse(event: str, data: Any) -> str:
        """Format a named SSE frame with JSON payload."""
        from conversation.conversation_history_helper import _to_json_safe
        payload = json.dumps(_to_json_safe(data), ensure_ascii=False)
        return f"event: {event}\ndata: {payload}\n\n"

    async def _persist_cancelled_turn(
        self,
        user_id: str,
        session_id: str,
        request_id: str,
        user_input: str,
        partial_answer: str = "",
    ) -> None:
        """Persist a cancelled/aborted turn so session reload matches client state."""
        if not hasattr(self, "conversation_helper") or not self.conversation_helper:
            return
        await asyncio.to_thread(
            self.conversation_helper.save_conversation,
            user_id=user_id,
            session_id=session_id,
            request_id=request_id,
            user_input=user_input,
            response=partial_answer,
            citations=[],
            suggested_questions=[],
            turn_metadata={"status": "cancelled"},
        )

    async def handle_stream(
        self,
        user_input: str,
        user_id: str,
        session_id: str,
        request_id: str,
        is_disconnected: Optional[Callable[[], Awaitable[bool]]] = None,
        debug: bool = False,
        preferences: Optional[Dict[str, Any]] = None,
        user_context: Optional[Dict[str, Any]] = None,
    ):
        """Typed SSE event stream (Phase-0 simulated token chunks) with real task cancellation."""
        persisted = False
        task = None
        stream_start = time.perf_counter()
        trace_active = bool(debug) and self._debug_trace_enabled()
        trace_id = request_id or get_id()
        trace_queue: Optional[asyncio.Queue] = asyncio.Queue() if trace_active else None
        token_queue: asyncio.Queue = asyncio.Queue()
        status_queue: asyncio.Queue = asyncio.Queue()
        loop = asyncio.get_running_loop()
        trace_callback = None
        if trace_queue is not None:

            def trace_callback(frame: Dict[str, Any]) -> None:
                try:
                    loop.call_soon_threadsafe(trace_queue.put_nowait, frame)
                except RuntimeError:
                    pass

        def token_callback(delta: str) -> None:
            if not delta:
                return
            try:
                loop.call_soon_threadsafe(token_queue.put_nowait, delta)
            except RuntimeError:
                pass

        def status_callback(evt: Dict[str, str]) -> None:
            if not evt:
                return
            try:
                loop.call_soon_threadsafe(status_queue.put_nowait, evt)
            except RuntimeError:
                pass

        def drain_statuses():
            events = []
            while not status_queue.empty():
                events.append(status_queue.get_nowait())
            return events

        def drain_trace_frames():
            frames = []
            if trace_queue is not None:
                while not trace_queue.empty():
                    frames.append(trace_queue.get_nowait())
            return frames

        def drain_tokens():
            chunks = []
            while not token_queue.empty():
                chunks.append(token_queue.get_nowait())
            return chunks

        def status_for_trace_frame(frame: Dict[str, Any]) -> Optional[Dict[str, str]]:
            node = str(frame.get("node") or frame.get("step") or frame.get("name") or "").lower()
            phase = str(frame.get("phase") or frame.get("event") or frame.get("status") or "").lower()
            if phase and phase not in {"start", "running"}:
                return None
            if "attachment_reader" in node:
                return {"step": "reading_attachment", "label": "Reading attachment..."}
            if "document_retriever" in node or "retriever" in node:
                return {"step": "retrieving", "label": "Searching knowledge base..."}
            if "web_search" in node or "tavily" in node or "duckduckgo" in node:
                return {"step": "web_search", "label": "Searching the web..."}
            if "router" in node:
                return {"step": "thinking", "label": "Thinking..."}
            if "llm" in node:
                return {"step": "generating", "label": "Thinking..."}
            return None

        tracer = RAGTracer.from_config(getattr(self, "config", None))
        try:
            with tracer.trace_span(
                "chat.stream",
                {
                    "user_id": user_id,
                    "session_id": session_id or "",
                    "request_id": request_id or "",
                    "langfuse.trace.input": user_input,
                    "langfuse.observation.input": user_input,
                    "gen_ai.request.model": self._trace_model_name() or "unknown",
                },
            ) as stream_span:
                yield self._format_sse("status", {"step": "thinking", "label": "Thinking..."})

                if is_disconnected and await is_disconnected():
                    await self._persist_cancelled_turn(user_id, session_id, request_id, user_input, "")
                    return

                handle_kwargs: Dict[str, Any] = {
                    "user_input": user_input,
                    "user_id": user_id,
                    "session_id": session_id,
                    "request_id": request_id,
                    "persist": False,
                    "token_callback": token_callback,
                    "status_callback": status_callback,
                    "preferences": preferences,
                }
                if user_context is not None:
                    handle_kwargs["user_context"] = user_context
                if trace_callback is not None:
                    handle_kwargs["trace_callback"] = trace_callback
                    handle_kwargs["trace_id"] = trace_id
                task = asyncio.create_task(self.handle_async(**handle_kwargs))
                recorded_trace_steps = []
                streamed_live_tokens = False
                last_emit_ts = time.perf_counter()

                while not task.done():
                    if is_disconnected and await is_disconnected():
                        task.cancel()
                        try:
                            await task
                        except asyncio.CancelledError:
                            pass
                        await self._persist_cancelled_turn(user_id, session_id, request_id, user_input, "")
                        self.logger.info(f"Cancelled in-flight task on client disconnect, request_id:{request_id}")
                        return
                    done, _ = await asyncio.wait({task}, timeout=0.05)
                    emitted_any = False
                    for frame in drain_trace_frames():
                        recorded_trace_steps.append(frame)
                        yield self._format_sse("trace", frame)
                        emitted_any = True
                        if not streamed_live_tokens:
                            dyn_status = status_for_trace_frame(frame)
                            if dyn_status:
                                yield self._format_sse("status", dyn_status)
                    for st in drain_statuses():
                        if not streamed_live_tokens:
                            yield self._format_sse("status", st)
                            emitted_any = True
                    for delta in drain_tokens():
                        if not streamed_live_tokens:
                            yield self._format_sse("status", {"step": "generating", "label": "Streaming response..."})
                            streamed_live_tokens = True
                        yield self._format_sse("token", {"delta": delta})
                        emitted_any = True
                    if emitted_any:
                        last_emit_ts = time.perf_counter()
                    elif not done and (time.perf_counter() - last_emit_ts) >= 10.0:
                        # SSE comment heartbeat keeps corporate proxies/ALBs from dropping idle streams
                        yield ": keep-alive\n\n"
                        last_emit_ts = time.perf_counter()
                    if done:
                        break

                result = await task
                # Drain any thread-safe enqueues scheduled from worker threads across event-loop ticks.
                for _ in range(3):
                    await asyncio.sleep(0)
                    for frame in drain_trace_frames():
                        recorded_trace_steps.append(frame)
                        yield self._format_sse("trace", frame)
                        if not streamed_live_tokens:
                            dyn_status = status_for_trace_frame(frame)
                            if dyn_status:
                                yield self._format_sse("status", dyn_status)
                    for delta in drain_tokens():
                        if not streamed_live_tokens:
                            yield self._format_sse("status", {"step": "generating", "label": "Streaming response..."})
                            streamed_live_tokens = True
                        yield self._format_sse("token", {"delta": delta})
                result_dict = result.to_dict() if hasattr(result, "to_dict") else result
                answer = result_dict.get("answer", "") if isinstance(result_dict, dict) else str(result_dict)
                citations = result_dict.get("citations", []) if isinstance(result_dict, dict) else []
                suggested_questions = result_dict.get("suggested_questions", []) if isinstance(result_dict, dict) else []
                turn_metadata = dict(result_dict.get("metadata", {})) if isinstance(result_dict, dict) else {}
                if recorded_trace_steps:
                    turn_metadata["trace_steps"] = recorded_trace_steps
                stream_span.set_attribute("rag.citations.count", len(citations))
                stream_span.set_attribute("gen_ai.usage.output_tokens", len(answer.split()) if answer else 0)
                stream_span.set_attribute("langfuse.trace.output", answer)
                stream_span.set_attribute("langfuse.observation.output", answer)

            if citations:
                yield self._format_sse("citations", {"citations": citations})

            if not streamed_live_tokens:
                yield self._format_sse("status", {"step": "generating", "label": "Streaming response..."})
                streamed_parts = []
                if answer:
                    chunk_size = 32
                    for idx, i in enumerate(range(0, len(answer), chunk_size)):
                        if idx % 4 == 0 and is_disconnected and await is_disconnected():
                            await self._persist_cancelled_turn(
                                user_id, session_id, request_id, user_input, "".join(streamed_parts)
                            )
                            self.logger.info(f"Client disconnected mid-stream, request_id:{request_id}")
                            return
                        chunk = answer[i:i + chunk_size]
                        streamed_parts.append(chunk)
                        yield self._format_sse("token", {"delta": chunk})

            turn_metadata.setdefault("status", "completed")
            resolved_trace_id = trace_id_for_request(request_id)
            turn_metadata["trace_id"] = resolved_trace_id
            turn_metadata["trace_summary"] = {
                "trace_id": resolved_trace_id,
                "request_id": request_id,
                "tools_used": list(turn_metadata.get("tools_used") or []),
                "citations_count": len(citations or []),
                "total_ms": elapsed_ms(stream_start),
                "status": turn_metadata["status"],
            }
            if hasattr(self, "conversation_helper") and self.conversation_helper:
                await asyncio.to_thread(
                    self.conversation_helper.save_conversation,
                    user_id=user_id,
                    session_id=session_id,
                    request_id=request_id,
                    user_input=user_input,
                    response=answer,
                    citations=citations,
                    suggested_questions=suggested_questions,
                    turn_metadata=turn_metadata,
                )
                persisted = True

            yield self._format_sse("final", {"data": result_dict, "user_input": user_input})
            yield self._format_sse("done", {})
        except asyncio.CancelledError:
            if task and not task.done():
                task.cancel()
            raise
        except Exception as e:
            if task and not task.done():
                task.cancel()
            self.logger.error(f"Error in streaming query processing: {str(e)}\n{traceback.format_exc()}")
            if trace_active:
                for frame in drain_trace_frames():
                    yield self._format_sse("trace", frame)
                yield self._format_sse(
                    "trace",
                    build_trace_frame(
                        "error",
                        "error",
                        output={"error_type": type(e).__name__, "error_message": str(e)},
                        duration_ms=elapsed_ms(stream_start),
                        trace_id=trace_id,
                        request_id=request_id,
                    ),
                )
            yield self._format_sse(
                "error",
                {
                    "error_message": "An internal error occurred while streaming the response.",
                    "request_id": request_id,
                    "persisted": persisted,
                },
            )
            yield self._format_sse("done", {})

    def _get_langgraph_agent(self):
        """Lazily initialize and reuse a single LangGraphRAGAgent so thread state persists."""
        agent = getattr(self, "_langgraph_agent", None)
        if agent is None:
            from handler.agent.langgraph_rag import LangGraphRAGAgent

            agent = LangGraphRAGAgent(self.llm, self.config)
            self._langgraph_agent = agent
        return agent

    async def _process_domain_query_async(
        self,
        user_input: str,
        user_id: str,
        session_id: str,
        request_id: str,
        persist: bool = True,
        token_callback: Optional[Callable[[str], None]] = None,
        status_callback: Optional[Callable[[Dict[str, str]], None]] = None,
        preferences: Optional[Dict[str, Any]] = None,
        user_context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Process domain query asynchronously without duplicating history into user_input.

        Engine dispatch (controlled by `features.use_langgraph`):
          - True  -> LangGraphRAGAgent: StateGraph pipeline with native `llm.astream` token
                     streaming and ACL-filtered retrieval (`user_context`).
          - False -> ReActAgent (default): tool-calling loop supporting both internal RAG
                     and `tavily_web_search`; streams via `_FinalAnswerStreamParser`.
        """
        use_langgraph = self.config.get_query_config("features.use_langgraph", False) is True
        if use_langgraph:
            # Initialize LangGraphRAGAgent off the event loop (loads offline models/Neo4j on first call)
            # so concurrent /health and /chat/histories requests never stall behind cold startup.
            agent = await asyncio.to_thread(self._get_langgraph_agent)
            lg_kwargs: Dict[str, Any] = {
                "user_id": user_id,
                "session_id": session_id,
                "request_id": request_id,
            }
            # Propagate least-privilege ACL context to Qdrant/Neo4j filters
            if user_context is not None:
                lg_kwargs["user_context"] = user_context
            # Enables direct token-by-token streaming from `_node_generate` (no JSON wrapper)
            if token_callback is not None:
                lg_kwargs["token_callback"] = token_callback
            if status_callback is not None:
                lg_kwargs["status_callback"] = status_callback
            if preferences is not None:
                lg_kwargs["preferences"] = preferences
            result = await agent.process_query(user_input, **lg_kwargs)
        else:
            agent = ReActAgent(self.llm, self.config)
            process_kwargs: Dict[str, Any] = {
                "user_id": user_id,
                "session_id": session_id,
                "request_id": request_id,
            }
            if token_callback is not None:
                process_kwargs["token_callback"] = token_callback
            if preferences is not None:
                process_kwargs["preferences"] = preferences
            result = await agent.process_query(user_input, **process_kwargs)
        response = result.to_dict() if hasattr(result, "to_dict") else result
        if persist:
            answer_text = response.get("answer", "") if isinstance(response, dict) else str(response)
            citations = response.get("citations", []) if isinstance(response, dict) else []
            suggested_questions = response.get("suggested_questions", []) if isinstance(response, dict) else []
            turn_metadata = dict(response.get("metadata", {})) if isinstance(response, dict) else {}
            turn_metadata.setdefault("status", "completed")
            # Always persist lightweight trace_summary (~200B) & deterministic trace_id
            # regardless of UI debug toggle, so historical turns remain traceable in Langfuse.
            resolved_trace_id = trace_id_for_request(request_id)
            turn_metadata["trace_id"] = resolved_trace_id
            turn_metadata.setdefault(
                "trace_summary",
                {
                    "trace_id": resolved_trace_id,
                    "request_id": request_id,
                    "tools_used": list(turn_metadata.get("tools_used") or []),
                    "citations_count": len(citations or []),
                    "status": turn_metadata["status"],
                },
            )

            await asyncio.to_thread(
                self.conversation_helper.save_conversation,
                user_id=user_id,
                session_id=session_id,
                request_id=request_id,
                user_input=user_input,
                response=answer_text,
                citations=citations,
                suggested_questions=suggested_questions,
                turn_metadata=turn_metadata,
            )
        return response

    def _process_domain_query(self, user_input: str, user_id: str, session_id: str, request_id: str) -> Dict[str, Any]:
        try:
            self.logger.info(f"Processing user domain query, request_id:{request_id}, user_input:{user_id}")
            original_query = user_input

            # add conversation history to the user input - the top 10 messages
            conversation_history = self.conversation_helper.get_conversation_history(user_id, session_id, limit=10)

            # log the count of histories loaded
            self.logger.info(f"Loaded {len(conversation_history)} conversation histories for user {user_id}")

            if len(conversation_history) > 0:
                conversation_history_str = "\n".join(
                    [f"{msg.user_input} ==> {msg.response}" for msg in conversation_history])
                user_input = f"{user_input}\n\nConversation History:\n{conversation_history_str}"

            # Process query
            response = self._process_query(user_input, user_id, session_id, request_id, original_query)

            # Track conversation response
            self.conversation_helper.save_conversation(
                user_id=user_id,
                session_id=session_id,
                request_id=request_id,
                user_input=original_query,
                response=str(response) if response is not None else ""
            )
            self.logger.info(
                f"Query processed successfully, request_id:{request_id}, user_input:{user_id}, response:{response}")
            return response

        except Exception as e:
            self.logger.error(
                f"Error in query processing: {str(e)}\n"
                f"User Input: {user_input}\n"
                f"Request ID: {request_id}\n"
                f"Stacktrace:\n{traceback.format_exc()}"
            )
            raise

    @staticmethod
    def _normalize_route(raw_route: Any) -> str:
        """Normalize semantic-router output (case, whitespace, markdown decoration)."""
        text = str(raw_route or "").strip().upper()
        stripped = text.lstrip("*`_-#> \t\r\n")
        match = re.match(r"^[A-Z_]+", stripped)
        if not match:
            return "DOMAIN_QUERY"
        return match.group(0)

    def _get_laya_router(self) -> Optional[LayaSystem1Router]:
        if getattr(self, "laya_router", None) is not None:
            return self.laya_router
        config = getattr(self, "config", None)
        if config is None or not hasattr(config, "get_router_config"):
            return None
        router_cfg = config.get_router_config()
        if not router_cfg.get("enabled") or router_cfg.get("type") != "laya":
            return None
        return get_shared_laya_router(
            model=router_cfg["model"],
            revision=router_cfg.get("revision"),
            greeting_threshold=router_cfg["greeting_threshold"],
            mode=router_cfg.get("mode", "active"),
            preload=router_cfg["preload"],
        )

    def _route_query(self, user_input: str, user_id: str, session_id: str, request_id: str) -> str:
        """Route the query via local Laya System 1 greeting pre-filter, escalating everything else to System 2."""
        self.logger.info(f"Routing query, user_input:{user_input}, request_id:{request_id}")
        router_meta = _router_trace_meta.get()

        shadow_pred = None
        laya_client = self._get_laya_router()
        if laya_client is not None:
            if getattr(laya_client, "mode", "active") == "shadow" and hasattr(laya_client, "classify_with_shadow"):
                # Run Laya shadow prediction concurrently with System 2 LLM so shadow mode adds ~0ms serial latency.
                import concurrent.futures

                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                    shadow_fut = pool.submit(laya_client.classify_with_shadow, user_input)
                    router_response = self.llm.invoke(
                        self.semantic_router_prompt.format(user_input=user_input)
                    )
                    try:
                        _, shadow_pred = shadow_fut.result(timeout=0.35)
                    except Exception:
                        shadow_pred = None
                normalized_route = self._normalize_route(extract_text_content(router_response).strip())
                if shadow_pred is not None:
                    payload = {
                        "event": "laya_shadow_eval",
                        "request_id": request_id,
                        "laya_choice": shadow_pred.choice,
                        "laya_conf": round(shadow_pred.confidence, 4) if shadow_pred.confidence is not None else None,
                        "skipped_reason": shadow_pred.skipped_reason,
                        "llm_route": normalized_route,
                        "agree": (shadow_pred.choice == normalized_route) if shadow_pred.choice is not None else None,
                    }
                    self.logger.info(json.dumps(payload, ensure_ascii=False))
                if router_meta is not None:
                    router_meta["model"] = self._trace_model_name()
                return normalized_route

            if hasattr(laya_client, "classify_with_shadow"):
                laya_res, shadow_pred = laya_client.classify_with_shadow(user_input)
            else:
                laya_res = laya_client.classify(user_input)
            if laya_res is not None:
                if router_meta is not None:
                    router_meta["model"] = laya_res.model
                    router_meta["confidence"] = laya_res.confidence
                self.logger.info(
                    f"Laya System 1 routed query to {laya_res.route} (confidence={laya_res.confidence:.2f})"
                )
                return laya_res.route

        router_response = self.llm.invoke(
            self.semantic_router_prompt.format(user_input=user_input)
        )

        normalized_route = self._normalize_route(extract_text_content(router_response).strip())
        if router_meta is not None:
            router_meta["model"] = self._trace_model_name()
        return normalized_route

    def _process_query(self, user_input: str, user_id: str, session_id: str, request_id: str, original_query: str) -> Dict[str, Any]:
        try:
            self.logger.info(f"Processing query, user_id:{user_id}, session_id:{session_id}, request_id:{request_id}, "
                             f"user_input:{user_id}")
            agent = ReActAgent(self.llm, self.config)
            import asyncio
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = None
            if loop and loop.is_running():
                import concurrent.futures
                with concurrent.futures.ThreadPoolExecutor() as executor:
                    result = executor.submit(asyncio.run, agent.process_query(user_input, user_id=user_id, session_id=session_id, request_id=request_id)).result()
            else:
                result = asyncio.run(agent.process_query(user_input, user_id=user_id, session_id=session_id, request_id=request_id))
            return result.to_dict() if hasattr(result, "to_dict") else result
        except Exception as e:
            self.logger.error(
                f"Error in query processing: {str(e)}\n"
                f"User Input: {user_input}\n"
                f"Request ID: {request_id}\n"
                f"Stacktrace:\n{traceback.format_exc()}"
            )
            raise

    def _handle_greeting(self, user_input: str, user_id: str, session_id: str, request_id: str) -> Any:
        """Alias for _process_greeting_query matching AC2 entry-point contract."""
        return self._process_greeting_query(user_input, user_id, session_id, request_id)

    def _process_greeting_query(self, user_input: str, user_id: str, session_id: str, request_id: str) -> Dict[str, Any]:
        """Process greeting messages with a friendly response"""
        self.logger.info(f"Processing greeting query, request_id:{request_id}, user_input:{user_id}")
        
        # Use LLM to generate a single contextual greeting
        greeting_prompt = """Generate a single, friendly greeting response to the user's message. 
        The response should be:
        - Short and natural (1-2 sentences max)
        - Warm and welcoming
        - No multiple options or explanations
        - No markdown formatting

        User message: """ + user_input
        
        self.logger.debug(f"Greeting prompt: {greeting_prompt}")
        response = extract_text_content(self.llm.invoke(greeting_prompt)).strip()
        self.logger.debug(f"Greeting response: {response}")
        
        final_response = QueryResponse(answer=response, citations=[], suggested_questions=[], metadata={})
        
        # Convert QueryResponse to JSON string before saving
        response_json = json.dumps(final_response.to_dict())
        
        # Track conversation with JSON string of QueryResponse
        self.conversation_helper.save_conversation(
            user_id=user_id,
            session_id=session_id,
            request_id=request_id,
            user_input=user_input,
            response=response_json  # Store as JSON string
        )
        self.logger.info(f"Query processed successfully, request_id:{request_id}, user_input:{user_id}, response:{final_response}")

        return final_response



if __name__ == "__main__":
    from config.common_settings import CommonConfig

    config = CommonConfig()
    config.setup_proxy()
    handler = QueryHandler(config.get_model("chatllm"), config.get_vector_store(), config)
    handler.handle("What's LORA?", "user_id", "session_id", "request_id")

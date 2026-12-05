import os
import traceback
import json
import asyncio
from typing import Dict, Any, Optional, Callable, Awaitable

from pydantic import BaseModel

from conversation.conversation_history_helper import ConversationHistoryHelper
from conversation.repositories import ConversationHistoryRepository
from handler.agent.react_agent import ReActAgent, QueryResponse
from observability.otel_tracer import RAGTracer
from utils.logging_util import logger
from utils.llm_content import extract_text_content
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
        route = self._route_query(user_input, user_id, session_id, request_id)
        self.logger.info(f"Query routed to {route}, request_id:{request_id}, user_input:{user_id}")

        # Process based on routing result, curretly we only support greeting and domain query, in the future we will support more types if any.
        if route == "GREETING":
            return self._process_greeting_query(user_input, user_id, session_id, request_id)
        elif route == "DOMAIN_QUERY":
            return self._process_domain_query(user_input, user_id, session_id, request_id)
        else:  # UNKNOWN
            return self._process_domain_query(user_input, user_id, session_id, request_id)

    async def handle_async(
        self,
        user_input: str,
        user_id: str,
        session_id: str,
        request_id: str,
        persist: bool = True,
    ) -> Dict[str, Any]:
        """Async handler for FastAPI endpoints (offloads sync LLM/DB calls to threadpool)."""
        self.logger.info(f"Handling async user query, request_id:{request_id}, user_id:{user_id}")
        tracer = getattr(self, "tracer", None) or RAGTracer(providers=["none"])
        with tracer.trace_span("route", {"user_id": user_id, "session_id": session_id or "", "request_id": request_id or ""}):
            route = await asyncio.to_thread(self._route_query, user_input, user_id, session_id, request_id)
        if route == "GREETING":
            return await asyncio.to_thread(self._process_greeting_query, user_input, user_id, session_id, request_id)
        with tracer.trace_span("generate", {"route": route, "request_id": request_id or ""}):
            return await self._process_domain_query_async(
                user_input, user_id, session_id, request_id, persist=persist
            )

    @staticmethod
    def _format_sse(event: str, data: Any) -> str:
        """Format a named SSE frame with JSON payload."""
        payload = json.dumps(data, ensure_ascii=False)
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
    ):
        """Typed SSE event stream (Phase-0 simulated token chunks) with real task cancellation."""
        persisted = False
        task = None
        tracer = RAGTracer.from_config(getattr(self, "config", None))
        try:
            with tracer.trace_span("stream", {"request_id": request_id or "", "session_id": session_id or ""}) as stream_span:
                yield self._format_sse("status", {"step": "routing", "label": "Routing query..."})

                if is_disconnected and await is_disconnected():
                    await self._persist_cancelled_turn(user_id, session_id, request_id, user_input, "")
                    return

                yield self._format_sse("status", {"step": "retrieving", "label": "Searching knowledge sources..."})
                task = asyncio.create_task(
                    self.handle_async(
                        user_input=user_input,
                        user_id=user_id,
                        session_id=session_id,
                        request_id=request_id,
                        persist=False,
                    )
                )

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
                    if done:
                        break

                result = await task
                result_dict = result.to_dict() if hasattr(result, "to_dict") else result
                answer = result_dict.get("answer", "") if isinstance(result_dict, dict) else str(result_dict)
                citations = result_dict.get("citations", []) if isinstance(result_dict, dict) else []
                suggested_questions = result_dict.get("suggested_questions", []) if isinstance(result_dict, dict) else []
                turn_metadata = dict(result_dict.get("metadata", {})) if isinstance(result_dict, dict) else {}
                stream_span.set_attribute("rag.citations.count", len(citations))
                stream_span.set_attribute("gen_ai.usage.output_tokens", len(answer.split()) if answer else 0)

            if citations:
                yield self._format_sse("citations", {"citations": citations})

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
    ) -> Dict[str, Any]:
        """Process domain query asynchronously without duplicating history into user_input."""
        use_langgraph = self.config.get_query_config("features.use_langgraph", False) is True
        if use_langgraph:
            agent = self._get_langgraph_agent()
        else:
            agent = ReActAgent(self.llm, self.config)
        result = await agent.process_query(user_input, user_id=user_id, session_id=session_id, request_id=request_id)
        response = result.to_dict() if hasattr(result, "to_dict") else result
        if persist:
            answer_text = response.get("answer", "") if isinstance(response, dict) else str(response)
            citations = response.get("citations", []) if isinstance(response, dict) else []
            suggested_questions = response.get("suggested_questions", []) if isinstance(response, dict) else []
            turn_metadata = dict(response.get("metadata", {})) if isinstance(response, dict) else {}
            turn_metadata.setdefault("status", "completed")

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

    def _route_query(self, user_input: str, user_id: str, session_id: str, request_id: str) -> str:
        """Route the query to appropriate handler based on semantic content"""
        self.logger.info(f"Routing query, user_input:{user_input}, request_id:{request_id}")

        router_response = self.llm.invoke(
            self.semantic_router_prompt.format(user_input=user_input)
        )

        route = extract_text_content(router_response).strip()
        return route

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

import os
import traceback
import json
import asyncio
from typing import Dict, Any

from pydantic import BaseModel

from conversation.conversation_history_helper import ConversationHistoryHelper
from conversation.repositories import ConversationHistoryRepository
from handler.agent.react_agent import ReActAgent, QueryResponse
from utils.logging_util import logger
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

    async def handle_async(self, user_input: str, user_id: str, session_id: str, request_id: str) -> Dict[str, Any]:
        """Async handler for FastAPI endpoints (offloads sync LLM/DB calls to threadpool)."""
        self.logger.info(f"Handling async user query, request_id:{request_id}, user_id:{user_id}")
        route = await asyncio.to_thread(self._route_query, user_input, user_id, session_id, request_id)
        if route == "GREETING":
            return await asyncio.to_thread(self._process_greeting_query, user_input, user_id, session_id, request_id)
        return await self._process_domain_query_async(user_input, user_id, session_id, request_id)

    async def handle_stream(self, user_input: str, user_id: str, session_id: str, request_id: str):
        """Phase-0 simulated SSE streaming: awaits handle_async then streams chunks.
        True token-level astream_events streaming is scoped to Phase 2 LangGraph migration.
        """
        try:
            result = await self.handle_async(
                user_input=user_input,
                user_id=user_id,
                session_id=session_id,
                request_id=request_id
            )
            result_dict = result.to_dict() if hasattr(result, "to_dict") else result
            answer = result_dict.get("answer", "") if isinstance(result_dict, dict) else str(result_dict)

            if answer:
                chunk_size = 32
                for i in range(0, len(answer), chunk_size):
                    token_event = {"type": "token", "content": answer[i:i + chunk_size]}
                    yield f"data: {json.dumps(token_event, ensure_ascii=False)}\n\n"

            final_event = {"type": "final", "data": result_dict, "user_input": user_input}
            yield f"data: {json.dumps(final_event, ensure_ascii=False)}\n\n"
            yield "data: [DONE]\n\n"
        except Exception as e:
            self.logger.error(f"Error in streaming query processing: {str(e)}\n{traceback.format_exc()}")
            error_event = {"type": "error", "error_message": "An internal error occurred while streaming the response."}
            yield f"data: {json.dumps(error_event, ensure_ascii=False)}\n\n"
            yield "data: [DONE]\n\n"

    async def _process_domain_query_async(self, user_input: str, user_id: str, session_id: str, request_id: str) -> Dict[str, Any]:
        """Process domain query asynchronously without duplicating history into user_input."""
        agent = ReActAgent(self.llm, self.config)
        result = await agent.process_query(user_input, user_id=user_id, session_id=session_id, request_id=request_id)
        response = result.to_dict() if hasattr(result, "to_dict") else result
        answer_text = response.get("answer", "") if isinstance(response, dict) else str(response)

        await asyncio.to_thread(
            self.conversation_helper.save_conversation,
            user_id=user_id,
            session_id=session_id,
            request_id=request_id,
            user_input=user_input,
            response=answer_text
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

        route = router_response.content.strip()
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
        response = self.llm.invoke(greeting_prompt).content.strip()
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

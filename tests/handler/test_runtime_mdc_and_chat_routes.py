"""Tests for Python 3.12 MDCTaskFactory, chat_routes fallback IDs, SuggestedQuestionsGenerator.is_enabled(), and ReActAgent thread offload."""

import asyncio
from contextvars import copy_context
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage


def test_mdc_task_factory_accepts_python_312_context_kwarg():
    """AC1: MDCTaskFactory.create_task accepts context= without TypeError and preserves MDCContext."""
    from utils.async_mdc import MDCContext, MDCTaskFactory

    async def runner():
        loop = asyncio.get_running_loop()
        loop.set_task_factory(MDCTaskFactory.create_task)
        MDCContext.set_context(request_id="req-ctx-1")
        try:
            async def sample():
                return MDCContext.get_context().get("request_id")

            task = asyncio.create_task(sample(), name="ctx-task", context=copy_context())
            return await task
        finally:
            MDCContext.clear_context()
            loop.set_task_factory(None)

    assert asyncio.run(runner()) == "req-ctx-1"


def test_chat_routes_generate_fallback_request_and_session_ids():
    """AC2: stream_query and process_query generate non-empty request_id and session_id when omitted or empty."""
    from api.chat_routes import router

    app = FastAPI()
    app.include_router(router)
    client = TestClient(app)

    stream_captured = {}
    async def fake_stream(**kwargs):
        stream_captured.update(kwargs)
        yield 'event: done\ndata: {}\n\n'

    query_captured = {}
    async def fake_handle_async(**kwargs):
        query_captured.update(kwargs)
        return {"answer": "hi", "citations": [], "suggested_questions": [], "metadata": {}}

    with patch("api.chat_routes.base_config") as mock_cfg, patch("api.chat_routes.QueryHandler") as MockHandler:
        mock_cfg.get_model.return_value = MagicMock()
        mock_cfg.get_vector_store.return_value = MagicMock()
        MockHandler.return_value.handle_stream = fake_stream
        MockHandler.return_value.handle_async = fake_handle_async

        # Omitted headers
        resp_stream = client.post("/stream", json={"user_input": "hello"}, headers={"X-User-Id": "u1"})
        assert resp_stream.status_code == 200
        assert stream_captured.get("request_id")
        assert stream_captured.get("session_id")
        assert resp_stream.headers.get("X-Request-Id") == stream_captured["request_id"]
        assert resp_stream.headers.get("X-Session-Id") == stream_captured["session_id"]

        # Empty-string headers
        stream_captured.clear()
        resp_empty = client.post(
            "/stream",
            json={"user_input": "hello"},
            headers={"X-User-Id": "u1", "X-Session-Id": "", "X-Request-Id": ""},
        )
        assert resp_empty.status_code == 200
        assert stream_captured.get("request_id")
        assert stream_captured.get("session_id")
        assert resp_empty.headers.get("X-Request-Id") == stream_captured["request_id"]
        assert resp_empty.headers.get("X-Session-Id") == stream_captured["session_id"]

        resp_query = client.post("/completion", json={"user_input": "hello"}, headers={"X-User-Id": "u1"})
        assert resp_query.status_code == 200
        assert query_captured.get("request_id")
        assert query_captured.get("session_id")
        assert resp_query.headers.get("X-Request-Id") == query_captured["request_id"]
        assert resp_query.headers.get("X-Session-Id") == query_captured["session_id"]


def test_suggested_questions_generator_uses_is_enabled():
    """AC3: SuggestedQuestionsGenerator.run() and ReActAgent respect is_enabled() for both True and False."""
    from handler.agent.react_agent import QueryResponse, ReActAgent
    from handler.tools.suggested_questions_generator import QuestionContext, SuggestedQuestionsGenerator

    mock_llm = MagicMock()
    mock_llm.invoke.return_value = AIMessage(content="1. What is Qdrant RRF?")
    mock_cfg = MagicMock()

    # Enabled branch
    mock_cfg.get_query_config.return_value = True
    sq = SuggestedQuestionsGenerator(llm=mock_llm, config=mock_cfg)
    assert not hasattr(sq, "enabled")
    questions = sq.run(QuestionContext(original_query="q", answer_content="ans", sources=[{"content": "doc"}]))
    assert len(questions) == 1
    assert "What is Qdrant RRF?" in questions[0]

    # Disabled branch must short-circuit without calling LLM
    mock_llm.invoke.reset_mock()
    mock_cfg.get_query_config.return_value = False
    assert sq.run(QuestionContext(original_query="q", answer_content="ans", sources=[{"content": "doc"}])) == []
    mock_llm.invoke.assert_not_called()

    # ReActAgent._create_query_response must also respect question_generator.is_enabled() == False
    agent = ReActAgent.__new__(ReActAgent)
    agent.logger = MagicMock()
    agent.citation_extractor = None
    agent.question_generator = sq
    resp = agent._create_query_response({"output": "ok", "intermediate_steps": []}, "q")
    assert isinstance(resp, QueryResponse)
    assert resp.suggested_questions == []
    mock_llm.invoke.assert_not_called()


def test_react_agent_process_query_offloads_create_query_response():
    """AC4: ReActAgent.process_query offloads _create_query_response via asyncio.to_thread."""
    import threading
    from handler.agent.react_agent import QueryResponse, ReActAgent

    main_thread_id = threading.get_ident()
    observed = {}

    agent = ReActAgent.__new__(ReActAgent)
    agent.logger = MagicMock()
    agent.config = MagicMock()
    agent.config.get_query_config.return_value = False
    agent.conversation_helper = MagicMock()
    agent.conversation_helper.get_conversation_history.return_value = []
    agent.memory = MagicMock()
    agent.agent_executor = MagicMock()
    agent.agent_executor.ainvoke = AsyncMock(return_value={"output": "hello", "intermediate_steps": []})
    agent._background_tasks = set()
    agent.llm_tracker = MagicMock()

    def fake_create(result, query):
        observed["thread_id"] = threading.get_ident()
        return QueryResponse(answer=result["output"], citations=[], suggested_questions=[], metadata={})

    agent._create_query_response = fake_create

    resp = asyncio.run(agent.process_query("hi", user_id="u1", session_id="s1", request_id="r1"))
    assert resp.answer == "hello"
    assert observed["thread_id"] != main_thread_id

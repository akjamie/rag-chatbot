"""Tests for Python 3.12 MDCTaskFactory, chat_routes fallback IDs, and SuggestedQuestionsGenerator.is_enabled."""

import asyncio
from contextvars import copy_context
from unittest.mock import MagicMock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage


def test_mdc_task_factory_accepts_python_312_context_kwarg():
    """AC1: MDCTaskFactory.create_task accepts context= and extra kwargs without TypeError."""
    from utils.async_mdc import MDCTaskFactory

    async def runner():
        loop = asyncio.get_running_loop()
        loop.set_task_factory(MDCTaskFactory.create_task)
        try:
            async def sample():
                return "ok"

            task = asyncio.create_task(sample(), name="ctx-task", context=copy_context())
            return await task
        finally:
            loop.set_task_factory(None)

    assert asyncio.run(runner()) == "ok"


def test_chat_routes_generate_fallback_request_and_session_ids():
    """AC2: stream_query and process_query generate non-empty request_id and session_id when omitted."""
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

        resp_stream = client.post("/stream", json={"user_input": "hello"}, headers={"X-User-Id": "u1"})
        assert resp_stream.status_code == 200
        assert stream_captured.get("request_id")
        assert stream_captured.get("session_id")
        assert resp_stream.headers.get("X-Request-Id") == stream_captured["request_id"]
        assert resp_stream.headers.get("X-Session-Id") == stream_captured["session_id"]

        resp_query = client.post("/completion", json={"user_input": "hello"}, headers={"X-User-Id": "u1"})
        assert resp_query.status_code == 200
        assert query_captured.get("request_id")
        assert query_captured.get("session_id")
        assert resp_query.headers.get("X-Request-Id") == query_captured["request_id"]
        assert resp_query.headers.get("X-Session-Id") == query_captured["session_id"]


def test_suggested_questions_generator_uses_is_enabled():
    """AC3: SuggestedQuestionsGenerator initialized with config runs without AttributeError on .enabled."""
    from handler.tools.suggested_questions_generator import QuestionContext, SuggestedQuestionsGenerator

    mock_llm = MagicMock()
    mock_llm.invoke.return_value = AIMessage(content="1. What is Qdrant RRF?")
    mock_cfg = MagicMock()
    mock_cfg.get_query_config.return_value = True

    sq = SuggestedQuestionsGenerator(llm=mock_llm, config=mock_cfg)
    assert not hasattr(sq, "enabled")
    questions = sq.run(QuestionContext(original_query="q", answer_content="ans", sources=[{"content": "doc"}]))
    assert len(questions) == 1
    assert "What is Qdrant RRF?" in questions[0]

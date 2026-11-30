import pytest
from datetime import datetime, UTC
from unittest.mock import Mock, MagicMock

from handler.generic_query_handler import QueryHandler, QueryResponse
from conversation.repositories import ConversationHistoryRepository
from conversation.conversation_history_helper import ConversationHistoryHelper
from conversation import ConversationHistory


@pytest.fixture
def mock_dependencies():
    # Create mock objects
    db_manager = MagicMock()
    db_manager.session.return_value.__enter__.return_value = Mock()
    db_manager.session.return_value.__exit__.return_value = None

    # Other mock objects
    llm = Mock()
    vector_store = Mock()
    config = Mock()
    config.get_db_manager.return_value = db_manager

    # Create repository with mocked db_manager
    repository = ConversationHistoryRepository(db_manager)
    # Mock the save method
    repository.save = MagicMock()
    conversation_helper = ConversationHistoryHelper(repository)

    # Create a mock conversation history
    mock_conversation = ConversationHistory(
        id="test_id",
        user_id="test_user",
        session_id="test_session",
        request_id="test_request",
        user_input="test input",
        response="test response",
        created_at=datetime.now(UTC),
        modified_at=datetime.now(UTC),
        created_by="test_user",
        modified_by="test_user"
    )

    # Configure the mock to return our conversation history
    db_manager.session.return_value.__enter__.return_value.query.return_value.filter_by.return_value.order_by.return_value.limit.return_value.all.return_value = [mock_conversation]

    return {
        'llm': llm,
        'vector_store': vector_store,
        'config': config,
        'db_manager': db_manager,
        'repository': repository,
        'conversation_helper': conversation_helper
    }


@pytest.fixture
def query_handler(mock_dependencies):
    handler = QueryHandler(
        llm=mock_dependencies['llm'],
        vector_store=mock_dependencies['vector_store'],
        config=mock_dependencies['config']
    )
    # Mock the logger
    handler.logger = Mock()
    handler.conversation_helper = mock_dependencies['conversation_helper']
    # Also mock the logger in conversation helper
    handler.conversation_helper.logger = Mock()
    return handler


class TestQueryHandler:
    def test_handle_greeting(self, query_handler, mock_dependencies):
        # Configure mock LLM responses
        mock_dependencies['llm'].invoke.side_effect = [
            Mock(content="GREETING"),
            Mock(content="Hello! How can I help you today?")
        ]

        result = query_handler.handle(
            user_input="hello",
            user_id="test_user",
            session_id="test_session",
            request_id="test_request"
        )

        assert isinstance(result, QueryResponse)
        assert "Hello!" in result.answer
        assert isinstance(result.citations, list)
        assert isinstance(result.suggested_questions, list)
        assert isinstance(result.metadata, dict)

    def test_handle_domain_query(self, query_handler, mock_dependencies):
        # Configure mock responses
        mock_dependencies['llm'].invoke.side_effect = [
            Mock(content="DOMAIN_QUERY")
        ]

        # Mock workflow response
        query_handler._process_query = Mock(return_value={
            "answer": "Test answer",
            "citations": ["citation1"],
            "suggested_questions": ["question1"],
            "metadata": {}
        })

        result = query_handler.handle(
            user_input="what is AI?",
            user_id="test_user",
            session_id="test_session",
            request_id="test_request"
        )

        assert result["answer"] == "Test answer"
        assert result["citations"] == ["citation1"]
        assert result["suggested_questions"] == ["question1"]

    def test_error_handling(self, query_handler, mock_dependencies):
        # Configure mock to raise an exception
        mock_dependencies['llm'].invoke.side_effect = Exception("Test error")

        with pytest.raises(Exception) as exc_info:
            query_handler.handle(
                user_input="test query",
                user_id="test_user",
                session_id="test_session",
                request_id="test_request"
            )

        assert str(exc_info.value) == "Test error"

    def test_conversation_tracking(self, query_handler, mock_dependencies):
        # Configure mock responses
        mock_dependencies['llm'].invoke.side_effect = [
            Mock(content="DOMAIN_QUERY")
        ]

        # Mock workflow response
        query_handler._process_query = Mock(return_value={
            "answer": "Test response",
            "citations": [],
            "suggested_questions": [],
            "metadata": {}
        })

        result = query_handler.handle(
            user_input="test query",
            user_id="test_user",
            session_id="test_session",
            request_id="test_request"
        )

        # Verify conversation was saved
        mock_repository = mock_dependencies['conversation_helper'].repository
        assert mock_repository.save.called
        saved_conversation = mock_repository.save.call_args[0][0]
        assert saved_conversation.user_id == "test_user"
        assert saved_conversation.session_id == "test_session"
        assert "test query" in saved_conversation.user_input

    def test_unknown_query_type(self, query_handler, mock_dependencies):
        # Configure mock to return unknown query type
        mock_dependencies['llm'].invoke.side_effect = [
            Mock(content="UNKNOWN")
        ]

        # Mock workflow response
        query_handler._process_query = Mock(return_value={
            "answer": "Test response",
            "citations": [],
            "suggested_questions": [],
            "metadata": {}
        })

        result = query_handler.handle(
            user_input="unknown query",
            user_id="test_user",
            session_id="test_session",
            request_id="test_request"
        )

        assert isinstance(result, dict)
        assert "answer" in result
        assert "citations" in result
        assert "suggested_questions" in result

    def test_single_document_retriever_run_and_non_rewriting_critic(self):
        """AC2: Verify DocumentRetriever threshold/top_k/parallel/HyDE and ResponseCritic non-rewriting."""
        import inspect
        import concurrent.futures
        from langchain_core.documents import Document
        from handler.tools.document_retriever import DocumentRetriever
        from handler.tools.response_critic import ResponseCritic

        sig = inspect.signature(DocumentRetriever.run)
        assert "query" in sig.parameters
        assert "relevance_threshold" in sig.parameters
        assert "max_documents" in sig.parameters

        # Exercise DocumentRetriever.run with mocked vectorstore and query_expander
        retriever = DocumentRetriever.__new__(DocumentRetriever)
        retriever.logger = Mock()
        retriever._executor = concurrent.futures.ThreadPoolExecutor(max_workers=2)
        retriever.max_documents = 2
        retriever.relevance_threshold = 0.7
        retriever.rerank_enabled = False
        retriever.reranker = None
        retriever.rerank_weight = 0.5
        retriever.vector_weight = 0.5
        retriever.config = Mock()
        retriever.config.get_query_config.side_effect = lambda key, default=None: {
            "search.top_k": 2,
            "search.relevance_threshold": 0.7,
            "search.graph_search_enabled": False,
            "search.hypothetical_answer_enabled": False,
        }.get(key, default)
        retriever.query_expander = Mock()
        retriever.query_expander.expand_query.return_value = ["expanded q"]
        retriever.hypothetical_generator = None

        doc_high = Document(page_content="high relevance doc", metadata={"source": "a.pdf", "relevance_score": 0.92})
        doc_mid = Document(page_content="mid relevance doc", metadata={"source": "b.pdf", "relevance_score": 0.78})
        doc_low = Document(page_content="low relevance doc", metadata={"source": "c.pdf", "relevance_score": 0.30})
        retriever.vectorstore = Mock()
        retriever.vectorstore.similarity_search_with_score.return_value = [
            (doc_high, 0.92),
            (doc_mid, 0.78),
            (doc_low, 0.30),
        ]
        retriever._rerank_documents = Mock(return_value=[doc_high, doc_mid, doc_low])

        results = retriever.run(query="test query")
        assert len(results) == 2
        assert all(d.metadata["relevance_score"] >= 0.7 for d in results)
        assert retriever.vectorstore.similarity_search_with_score.call_count == 2

        # Verify HyDE guard when hypothetical_answer_enabled=True but generator is None
        retriever.config.get_query_config.side_effect = lambda key, default=None: {
            "search.top_k": 2,
            "search.relevance_threshold": 0.7,
            "search.graph_search_enabled": False,
            "search.hypothetical_answer_enabled": True,
        }.get(key, default)
        hyde_results = retriever.run(query="test query")
        assert len(hyde_results) == 2

        # Exercise ResponseCritic.run with features.critic_rewrite=False (>200 chars must not be truncated)
        critic = ResponseCritic.__new__(ResponseCritic)
        critic.logger = Mock()
        critic.config = Mock()
        critic.config.get_query_config.return_value = False
        critic._critique_response = Mock(return_value=["Could be shorter"])
        critic._enhance_response = Mock(side_effect=AssertionError("Should not rewrite when critic_rewrite=False"))
        long_answer = "A" * 260
        critiqued = critic.run(user_input="q", response=long_answer, context={"documents": []})
        assert critiqued == long_answer
        critic._enhance_response.assert_not_called()

    def test_react_agent_memory_and_citations_wiring(self):
        """AC1/AC2: Verify ReActAgent avoids memory double-write, wires citations/suggestions, and holds critic task."""
        import asyncio
        from langchain_core.documents import Document
        from handler.agent.react_agent import ReActAgent
        from handler.tools.citation_extractor import CitationExtractor

        agent = ReActAgent.__new__(ReActAgent)
        agent.logger = Mock()
        agent.config = Mock()
        agent.config.get_query_config.side_effect = lambda key, default=None: {
            "features.async_critic": True,
            "features.citations_enabled": True,
        }.get(key, default)
        agent._background_tasks = set()

        from langchain_classic.memory import ConversationBufferMemory
        agent.memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True, output_key="output")
        agent.conversation_helper = Mock()
        agent.conversation_helper.get_conversation_history.return_value = [
            Mock(user_input="prev q", response="prev a")
        ]
        agent.llm_tracker = Mock()
        agent.citation_extractor = CitationExtractor(agent.config)
        agent.question_generator = Mock()
        agent.question_generator.is_enabled = True
        agent.question_generator.run.return_value = ["Next question?"]
        agent.response_critic = Mock()
        agent.response_critic._critique_response.return_value = []

        async def fake_ainvoke(payload):
            assert "chat_history" not in payload
            return {
                "output": "Final synthesized answer",
                "intermediate_steps": [
                    (Mock(tool="document_retriever", tool_input="q"), [
                        Document(page_content="Snippet body", metadata={"source": "doc.pdf", "page_no": 3, "relevance_score": 0.91})
                    ])
                ]
            }

        agent.agent_executor = Mock()
        agent.agent_executor.ainvoke = fake_ainvoke

        async def run_twice():
            r1 = await agent.process_query("hello", "u1", "s1", "r1")
            r2 = await agent.process_query("hello2", "u1", "s1", "r2")
            if agent._background_tasks:
                await asyncio.gather(*list(agent._background_tasks), return_exceptions=True)
            return r1, r2

        r1, r2 = asyncio.run(run_twice())
        assert len(agent.memory.chat_memory.messages) == 2
        assert len(r1.citations) == 1
        assert r1.citations[0]["source"] == "doc.pdf"
        assert r1.citations[0]["page_no"] == 3
        assert r1.suggested_questions == ["Next question?"]
        assert "tool_outputs" in r1.metadata
        assert r2.answer == "Final synthesized answer"

    def test_async_handler_persistence_and_streaming_routes(self):
        """AC3: Verify handle_async persists plain answer, handle_stream hides raw errors, and TestClient hits routes."""
        import asyncio
        from fastapi.testclient import TestClient
        from unittest.mock import patch
        from api.chat_routes import router
        from fastapi import FastAPI
        from utils.async_mdc import setup_mdc

        # Verify setup_mdc does not raise or warn when no loop is running
        setup_mdc()

        handler = QueryHandler.__new__(QueryHandler)
        handler.logger = Mock()
        handler.llm = Mock()
        handler.config = Mock()
        handler._route_query = Mock(return_value="DOMAIN_QUERY")
        handler.conversation_helper = Mock()

        with patch("handler.generic_query_handler.ReActAgent") as MockAgent:
            mock_instance = MockAgent.return_value
            async def fake_process(q, user_id, session_id, request_id):
                assert "Conversation History:" not in q
                return {
                    "answer": "Plain answer text",
                    "citations": [{"marker": 1, "source": "a.pdf"}],
                    "suggested_questions": ["Follow up?"],
                    "metadata": {}
                }
            mock_instance.process_query = fake_process

            res = asyncio.run(handler.handle_async("What is RAG?", "u1", "s1", "r1"))
            assert res["answer"] == "Plain answer text"
            handler.conversation_helper.save_conversation.assert_called_once()
            saved_kwargs = handler.conversation_helper.save_conversation.call_args.kwargs
            assert saved_kwargs["response"] == "Plain answer text"

        # Verify handle_stream error path masks raw exception and emits [DONE]
        async def failing_handle_async(**kwargs):
            raise RuntimeError("secret_db_password_leak")
        handler.handle_async = failing_handle_async

        async def collect_err():
            return [e async for e in handler.handle_stream("hi", "u1", "s1", "r1")]

        err_events = asyncio.run(collect_err())
        assert not any("secret_db_password_leak" in e for e in err_events)
        assert any(e.startswith("event: error\n") for e in err_events)
        assert err_events[-1] == "event: done\ndata: [DONE]\n\n"

        # Verify real FastAPI TestClient calls on /api/chat/query and /stream
        test_app = FastAPI()
        test_app.include_router(router)
        client = TestClient(test_app)

        with patch("api.chat_routes.base_config") as mock_base_cfg, \
             patch("api.chat_routes.QueryHandler") as MockHandlerCls:
            mock_base_cfg.get_model.return_value = Mock()
            mock_base_cfg.get_vector_store.return_value = Mock()
            inst = MockHandlerCls.return_value
            async def ok_async(**kwargs):
                return {"answer": "ok", "citations": [], "suggested_questions": [], "metadata": {}}
            async def ok_stream(**kwargs):
                yield 'data: {"type": "token", "content": "ok"}\n\n'
                yield 'data: [DONE]\n\n'
            inst.handle_async = ok_async
            inst.handle_stream = ok_stream

            r_query = client.post("/api/chat/query", json={"user_input": "hello"}, headers={"X-User-Id": "u1"})
            assert r_query.status_code == 200
            assert r_query.json()["data"]["answer"] == "ok"

            r_stream = client.post("/stream", json={"user_input": "hello"}, headers={"X-User-Id": "u1"})
            assert r_stream.status_code == 200
            assert "data: [DONE]" in r_stream.text

        # Verify mid-stream aclose() does not raise RuntimeError (R2-#1)
        async def test_mid_stream_aclose():
            async def slow_ok(**kwargs):
                return {"answer": "A" * 100, "citations": [], "suggested_questions": [], "metadata": {}}
            handler.handle_async = slow_ok
            gen = handler.handle_stream("hi", "u1", "s1", "r1")
            first = await gen.__anext__()
            assert first.startswith("event: status\n")
            await gen.aclose()

        asyncio.run(test_mid_stream_aclose())

        # Verify concurrent handle_async calls overlap off the event loop (R1-#1 / Advisory #3)
        import time
        conc_handler = QueryHandler.__new__(QueryHandler)
        conc_handler.logger = Mock()
        def slow_sync_route(user_input, user_id, session_id, request_id):
            time.sleep(0.25)
            return "GREETING"

        conc_handler._route_query = slow_sync_route
        conc_handler._process_greeting_query = lambda u, uid, sid, rid: {"answer": "hi", "citations": [], "suggested_questions": [], "metadata": {}}

        async def run_concurrent():
            t0 = time.perf_counter()
            r1, r2 = await asyncio.gather(
                conc_handler.handle_async("hi1", "u1", "s1", "r1"),
                conc_handler.handle_async("hi2", "u1", "s1", "r2"),
            )
            elapsed = time.perf_counter() - t0
            return r1, r2, elapsed

        _, _, elapsed = asyncio.run(run_concurrent())
        assert elapsed < 0.45, f"Expected concurrent overlap (<0.45s), got {elapsed:.2f}s"


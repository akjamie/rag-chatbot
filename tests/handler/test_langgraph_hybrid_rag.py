"""Tests for Phase 2: LangGraph StateGraph, Qdrant RRF hybrid retrieval, and RerankerAdapter."""

import asyncio
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from langchain_core.documents import Document
from langchain_core.messages import AIMessage

from handler.agent.langgraph_rag import LangGraphRAGAgent
from handler.generic_query_handler import QueryHandler
from handler.tools.document_retriever import DocumentRetriever
from handler.tools.reranker_adapter import RerankerAdapter


def test_langgraph_rag_agent_executes_and_checkpoints():
    """AC1: LangGraphRAGAgent runs retrieve -> generate -> postprocess and checkpoints state."""
    fake_llm = MagicMock()
    fake_llm.invoke.return_value = AIMessage(content="Docling preserves table structure [1].")

    fake_config = MagicMock()
    fake_config.get_query_config.side_effect = lambda key, default=None: {
        "features.strict_grounding": False,
        "output.generate_suggested_documents": False,
        "observability.providers": ["none"],
    }.get(key, default)

    fake_retriever = MagicMock()
    fake_retriever.run.return_value = [
        Document(
            page_content="Docling uses TableFormer v2 for tables.",
            metadata={"doc_id": "doc-1", "source": "arch.pdf", "heading_path": "Parsing", "page_no": 3, "relevance_score": 0.91},
        )
    ]

    agent = LangGraphRAGAgent(llm=fake_llm, config=fake_config, retriever=fake_retriever)
    agent.question_generator.is_enabled = False
    agent.citation_extractor = None

    result = asyncio.run(
        agent.process_query("How are tables parsed?", user_id="u1", session_id="s-lg-1", request_id="req-1")
    )

    assert "Table" in result["answer"] or "table" in result["answer"]
    assert len(result["citations"]) == 1
    assert result["citations"][0]["doc_id"] == "doc-1"
    assert result["refusal"] is None
    assert result["confidence"] == 0.91
    assert result["trace_summary"]["engine"] == "langgraph"
    assert set(["retrieve", "generate", "postprocess"]).issubset(
        set(result["trace_summary"]["nodes"])
    )

    # Verify thread state was persisted in checkpointer
    saved = agent.checkpointer.get({"configurable": {"thread_id": "s-lg-1"}})
    assert saved is not None


def test_langgraph_rag_agent_strict_refusal_without_evidence():
    """AC2: Strict grounding returns structured refusal when no documents are retrieved."""
    fake_llm = MagicMock()
    fake_config = MagicMock()
    fake_config.get_query_config.side_effect = lambda key, default=None: {
        "features.strict_grounding": True,
        "observability.providers": ["none"],
    }.get(key, default)

    fake_retriever = MagicMock()
    fake_retriever.run.return_value = []

    agent = LangGraphRAGAgent(llm=fake_llm, config=fake_config, retriever=fake_retriever)
    agent.question_generator.is_enabled = False

    result = asyncio.run(
        agent.process_query("What is the Tier 1 policy?", user_id="u1", session_id="s-lg-2", request_id="req-2")
    )

    assert result["refusal"] is not None
    assert result["refusal"]["code"] == "INSUFFICIENT_EVIDENCE"
    assert result["confidence"] == 0.0
    assert not fake_llm.invoke.called


def test_document_retriever_qdrant_hybrid_rrf():
    """AC3: DocumentRetriever runs Qdrant Prefetch(dense+sparse) + Fusion.RRF when hybrid_enabled."""
    retriever = DocumentRetriever.__new__(DocumentRetriever)
    retriever.logger = MagicMock()
    retriever.config = MagicMock()
    retriever.config.get_query_config.side_effect = lambda key, default=None: {
        "search.hybrid_enabled": True,
        "search.graph_search_enabled": False,
        "search.hypothetical_answer_enabled": False,
        "search.relevance_threshold": 0.0,
        "search.top_k": 5,
    }.get(key, default)
    retriever.query_expander = MagicMock()
    retriever.query_expander.expand_query.return_value = []
    retriever.hypothetical_generator = None
    retriever.rerank_enabled = False
    retriever.reranker = None
    retriever.nlp = None
    retriever.max_documents = 5
    retriever.relevance_threshold = 0.0
    retriever.vector_weight = 0.3
    retriever.rerank_weight = 0.7
    retriever._executor = SimpleNamespace(map=lambda fn, items: [fn(i) for i in items])
    retriever.hybrid_encoder = SimpleNamespace(
        encode_query=lambda _q: {
            "dense": [0.1, 0.2, 0.3],
            "sparse": {"indices": [10, 20], "values": [0.8, 0.5]},
        }
    )

    fake_point = SimpleNamespace(
        score=0.88,
        payload={
            "page_content": "Hybrid RRF result",
            "metadata": {"doc_id": "d-rrf", "source": "rrf.pdf"},
        },
    )
    retriever.vectorstore = MagicMock()
    retriever.vectorstore.collection_name = "rag_docs"
    retriever.vectorstore.client = MagicMock()
    retriever.vectorstore.client.query_points.return_value = SimpleNamespace(points=[fake_point])

    docs = retriever.run(query="hybrid search")

    assert len(docs) == 1
    assert docs[0].page_content == "Hybrid RRF result"
    assert docs[0].metadata["vector_score"] == 0.88
    retriever.vectorstore.client.query_points.assert_called_once()
    call_kwargs = retriever.vectorstore.client.query_points.call_args.kwargs
    assert len(call_kwargs["prefetch"]) == 2
    assert call_kwargs["prefetch"][0].using == "dense"
    assert call_kwargs["prefetch"][1].using == "sparse"


def test_reranker_adapter_normalizes_cross_encoder_and_flag_reranker():
    """AC4: RerankerAdapter normalizes predict() and compute_score() backends."""
    cross_encoder_mock = MagicMock()
    cross_encoder_mock.predict.return_value = [0.92, 0.31]
    adapter_ce = RerankerAdapter(cross_encoder_mock)
    assert adapter_ce.compute_score("q", ["p1", "p2"]) == [0.92, 0.31]

    flag_mock = MagicMock(spec=["compute_score"])
    flag_mock.compute_score.return_value = [0.85, 0.44]
    adapter_flag = RerankerAdapter(flag_mock)
    assert adapter_flag.compute_score("q", ["p1", "p2"]) == [0.85, 0.44]


def test_query_handler_routes_domain_query_to_langgraph_when_enabled():
    """Verify QueryHandler._process_domain_query_async reuses a single LangGraphRAGAgent across calls."""
    handler = QueryHandler.__new__(QueryHandler)
    handler.llm = MagicMock()
    handler.config = MagicMock()
    handler.config.get_query_config.side_effect = lambda key, default=None: {
        "features.use_langgraph": True,
    }.get(key, default)
    handler.conversation_helper = MagicMock()

    with patch("handler.agent.langgraph_rag.LangGraphRAGAgent") as mock_lg_cls:
        mock_instance = mock_lg_cls.return_value
        async def _fake_process(*args, **kwargs):
            return {
                "answer": "LangGraph answer",
                "citations": [],
                "suggested_questions": [],
                "metadata": {"status": "completed", "engine": "langgraph"},
            }
        mock_instance.process_query.side_effect = _fake_process

        resp1 = asyncio.run(
            handler._process_domain_query_async("hello", "u1", "s1", "r1", persist=False)
        )
        resp2 = asyncio.run(
            handler._process_domain_query_async("follow up", "u1", "s1", "r2", persist=False)
        )
        assert resp1["answer"] == "LangGraph answer"
        assert resp2["answer"] == "LangGraph answer"
        mock_lg_cls.assert_called_once()


def test_async_postgres_checkpointer_lifecycle(monkeypatch):
    """Verify AsyncConnectionPool.open() and AsyncPostgresSaver.setup() run once when POSTGRES_URI is set."""
    import sys
    import types
    from handler.agent.langgraph_rag import build_checkpointer

    monkeypatch.setenv("POSTGRES_URI", "postgresql://postgres:pass@localhost:5432/rag_chatbot")

    opened = []
    setup_called = []

    class FakePool:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        async def open(self):
            opened.append(True)

        async def close(self):
            opened.append("closed")

    class FakeSaver:
        def __init__(self, pool):
            self.pool = pool

        async def setup(self):
            setup_called.append(True)

    fake_pg_aio = types.ModuleType("langgraph.checkpoint.postgres.aio")
    fake_pg_aio.AsyncPostgresSaver = FakeSaver
    fake_pool_mod = types.ModuleType("psycopg_pool")
    fake_pool_mod.AsyncConnectionPool = FakePool

    monkeypatch.setitem(sys.modules, "langgraph.checkpoint.postgres.aio", fake_pg_aio)
    monkeypatch.setitem(sys.modules, "psycopg_pool", fake_pool_mod)

    saver, pool = build_checkpointer()
    assert isinstance(saver, FakeSaver)
    assert isinstance(pool, FakePool)

    fake_config = MagicMock()
    fake_config.get_query_config.return_value = ["none"]
    agent = LangGraphRAGAgent.__new__(LangGraphRAGAgent)
    agent.checkpointer = saver
    agent._pg_pool = pool
    agent._checkpointer_ready = False
    agent._setup_lock = asyncio.Lock()

    asyncio.run(agent._ensure_checkpointer_ready())
    asyncio.run(agent._ensure_checkpointer_ready())
    assert opened == [True]
    assert setup_called == [True]
    asyncio.run(agent.aclose())
    assert opened[-1] == "closed"


def test_qwen3_causallm_reranker_yes_no_logits():
    """Verify Qwen3CausalLMReranker computes P(yes) from yes/no token logits."""
    import torch
    from handler.tools.reranker_adapter import Qwen3CausalLMReranker

    fake_tokenizer = MagicMock()
    fake_tokenizer.convert_tokens_to_ids.side_effect = lambda tok: {"yes": 1, "no": 0}[tok]
    fake_tokenizer.return_value = {"input_ids": torch.zeros((2, 4), dtype=torch.long)}

    # Row 0: yes_logit (2.0) > no_logit (0.0) -> high score
    # Row 1: yes_logit (0.0) < no_logit (2.0) -> low score
    logits_tensor = torch.tensor([[[0.0, 2.0]], [[2.0, 0.0]]])
    fake_model = MagicMock(return_value=SimpleNamespace(logits=logits_tensor))

    reranker = Qwen3CausalLMReranker(
        model_name="Qwen/Qwen3-Reranker-0.6B",
        model=fake_model,
        tokenizer=fake_tokenizer,
    )
    scores = RerankerAdapter(reranker).compute_score("what is rag?", ["relevant", "irrelevant"])
    assert len(scores) == 2
    assert scores[0] > 0.85
    assert scores[1] < 0.15


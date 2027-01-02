"""Tests for Phase 3: Adaptive-RAG routing, zero-LLM CRAG, bounded multi-hop, search_graph, and ACL pre-filtering."""

import asyncio
from types import SimpleNamespace
from unittest.mock import MagicMock

from langchain_core.documents import Document
from langchain_core.messages import AIMessage

from handler.agent.adaptive_router import classify_query_route, evaluate_retrieval_crag
from handler.agent.langgraph_rag import LangGraphRAGAgent
from handler.tools.document_retriever import DocumentRetriever, build_qdrant_acl_filter


def test_adaptive_router_direct_skips_retrieval():
    """AC1: Greetings route to 'direct' and skip DocumentRetriever.run."""
    assert classify_query_route("Hello!") == "direct"
    assert classify_query_route("What is RAG?") == "fast"
    assert classify_query_route("Compare Docling and PyMuPDF and explain the impact of chunking") == "agentic"

    fake_llm = MagicMock()
    fake_llm.invoke.return_value = AIMessage(content="Hello! How can I help?")
    fake_config = MagicMock()
    fake_config.get_query_config.side_effect = lambda key, default=None: {
        "features.strict_grounding": True,
        "observability.providers": ["none"],
    }.get(key, default)
    fake_retriever = MagicMock()

    agent = LangGraphRAGAgent(llm=fake_llm, config=fake_config, retriever=fake_retriever)
    agent.question_generator.is_enabled = False

    res = asyncio.run(agent.process_query("Hello!", user_id="u1", session_id="s-direct", request_id="r-1"))
    assert res["trace_summary"]["route"] == "direct"
    assert res["refusal"] is None
    assert not fake_retriever.run.called


def test_crag_evaluator_and_bounded_multihop_loop():
    """AC2: Zero-LLM CRAG triggers bounded refine loop (<= max_hops) with on-demand search_graph."""
    low_doc = Document(page_content="weak match", metadata={"relevance_score": 0.25})
    high_doc = Document(page_content="strong match", metadata={"relevance_score": 0.88, "doc_id": "d-2"})
    assert evaluate_retrieval_crag([low_doc]) == "incorrect"
    assert evaluate_retrieval_crag([Document(page_content="mid", metadata={"relevance_score": 0.55})]) == "ambiguous"
    assert evaluate_retrieval_crag([high_doc]) == "correct"

    fake_llm = MagicMock()
    fake_llm.invoke.return_value = AIMessage(content="Synthesized multi-hop answer [1].")
    fake_config = MagicMock()
    fake_config.get_query_config.side_effect = lambda key, default=None: {
        "features.strict_grounding": False,
        "observability.providers": ["none"],
    }.get(key, default)

    fake_retriever = MagicMock()
    fake_retriever.run.side_effect = [[low_doc], [high_doc]]
    fake_retriever.search_graph.return_value = [
        Document(page_content="graph entity relation", metadata={"relevance_score": 0.72, "doc_id": "g-1"})
    ]

    agent = LangGraphRAGAgent(llm=fake_llm, config=fake_config, retriever=fake_retriever)
    agent.question_generator.is_enabled = False
    agent.citation_extractor = None

    res = asyncio.run(
        agent.process_query(
            "Compare Docling and PyMuPDF across table extraction?",
            user_id="u1",
            session_id="s-agentic",
            request_id="r-2",
            max_hops=3,
        )
    )
    assert res["trace_summary"]["route"] == "agentic"
    assert res["trace_summary"]["hop_count"] == 1
    assert res["trace_summary"]["crag_verdict"] == "correct"
    assert "refine" in res["trace_summary"]["nodes"]
    assert fake_retriever.run.call_count == 2
    assert fake_retriever.search_graph.call_count == 1

    # Verify max_hops=10 is clamped to 4 and strict_grounding refuses on incorrect CRAG
    fake_retriever_bad = MagicMock()
    fake_retriever_bad.run.return_value = [low_doc]
    fake_retriever_bad.search_graph.return_value = []
    fake_config_strict = MagicMock()
    fake_config_strict.get_query_config.side_effect = lambda key, default=None: {
        "features.strict_grounding": True,
        "observability.providers": ["none"],
    }.get(key, default)
    agent_strict = LangGraphRAGAgent(llm=fake_llm, config=fake_config_strict, retriever=fake_retriever_bad)
    agent_strict.question_generator.is_enabled = False
    res_clamped = asyncio.run(
        agent_strict.process_query(
            "Compare A and B across C?",
            user_id="u1",
            session_id="s-clamp",
            request_id="r-clamp",
            max_hops=10,
        )
    )
    # Low-relevance non-empty hits cap at 1 refine hop before falling back (avoiding dead retries)
    assert res_clamped["trace_summary"]["hop_count"] == 1
    assert fake_retriever_bad.run.call_count == 2  # initial + 1 refine hop
    assert res_clamped["refusal"] is not None
    assert res_clamped["refusal"]["code"] == "INSUFFICIENT_EVIDENCE"


def test_acl_prefilter_and_search_graph_on_demand():
    """AC3: build_qdrant_acl_filter always enforces status=='INDEXED' and empty acl_groups."""
    default_filter = build_qdrant_acl_filter(None)
    assert default_filter is not None
    assert len(default_filter.must) == 1
    assert default_filter.must[0].key == "metadata.status"

    empty_acl_filter = build_qdrant_acl_filter({"acl_groups": []})
    assert len(empty_acl_filter.must) == 2

    q_filter = build_qdrant_acl_filter(
        {
            "acl_groups": ["eng", "platform"],
            "allowed_sensitivities": ["public", "internal"],
            "allowed_tiers": [1, 2],
        }
    )
    assert q_filter is not None
    assert len(q_filter.must) == 4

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
        encode_query=lambda _q: {"dense": [0.1, 0.2], "sparse": {"indices": [1], "values": [0.9]}}
    )
    retriever.vectorstore = MagicMock()
    retriever.vectorstore.collection_name = "rag_docs"
    retriever.vectorstore.client = MagicMock()
    retriever.vectorstore.client.query_points.return_value = SimpleNamespace(points=[])

    retriever.run(
        query="architecture",
        user_context={"acl_groups": ["eng"], "allowed_sensitivities": ["public", "internal"]},
    )
    call_kwargs = retriever.vectorstore.client.query_points.call_args.kwargs
    assert call_kwargs["query_filter"] is not None
    assert len(call_kwargs["query_filter"].must) == 3

    # Verify on-demand search_graph
    retriever.graph_store_helper = MagicMock()
    retriever.graph_store_helper.find_related_chunks.return_value = [
        Document(page_content="graph node", metadata={})
    ]
    g_docs = retriever.search_graph("architecture")
    assert len(g_docs) == 1
    assert g_docs[0].metadata["relevance_score"] == 0.75

"""Tests for Phase 4: LightRAG dual-level retrieval pilot, DocumentRetriever integration, and multi-hop benchmark."""

from types import SimpleNamespace
from unittest.mock import MagicMock

from langchain_core.documents import Document

from handler.tools.lightrag_pilot import LightRAGPilot


def _corpus_and_relations():
    docs = [
        Document(
            page_content="Project Apollo uses Qdrant Hybrid RRF for dense and sparse retrieval.",
            metadata={
                "doc_id": "doc_1",
                "source": "apollo.md",
                "status": "INDEXED",
                "acl_groups": ["eng"],
                "entities": ["Project Apollo", "Qdrant Hybrid RRF"],
                "themes": ["retrieval architecture"],
            },
        ),
        Document(
            page_content="Qdrant Hybrid RRF requires named dense and sparse Prefetch vectors configured by Atlas Gatekeeper.",
            metadata={
                "doc_id": "doc_2",
                "source": "rrf.md",
                "status": "INDEXED",
                "acl_groups": ["public"],
                "entities": ["Qdrant Hybrid RRF", "Atlas Gatekeeper"],
                "themes": ["vector indexing", "retrieval architecture"],
            },
        ),
        Document(
            page_content="Atlas Gatekeeper enforces a 30-day recertification SLA for Tier 1 compliance.",
            metadata={
                "doc_id": "doc_3",
                "source": "sla.md",
                "status": "INDEXED",
                "acl_groups": ["eng"],
                "entities": ["Atlas Gatekeeper", "Tier 1 compliance"],
                "themes": ["governance", "compliance"],
            },
        ),
        Document(
            page_content="Project Apollo secret HR compensation addendum.",
            metadata={
                "doc_id": "doc_hr",
                "source": "hr.md",
                "status": "INDEXED",
                "acl_groups": ["hr"],
                "entities": ["Project Apollo"],
                "themes": ["compensation"],
            },
        ),
        Document(
            page_content="Project Apollo quarantined draft notes.",
            metadata={
                "doc_id": "doc_quarantined",
                "source": "q.md",
                "status": "QUARANTINED",
                "acl_groups": ["public"],
                "entities": ["Project Apollo"],
            },
        ),
        Document(
            page_content="Project Apollo missing status document.",
            metadata={
                "doc_id": "doc_no_status",
                "source": "nostatus.md",
                "acl_groups": ["public"],
                "entities": ["Project Apollo"],
            },
        ),
        Document(
            page_content="Project Apollo missing acl_groups document.",
            metadata={
                "doc_id": "doc_no_acl",
                "source": "noacl.md",
                "status": "INDEXED",
                "entities": ["Project Apollo"],
            },
        ),
    ]
    relations = [
        ("Project Apollo", "USES", "Qdrant Hybrid RRF"),
        ("Qdrant Hybrid RRF", "CONFIGURED_BY", "Atlas Gatekeeper"),
    ]
    return docs, relations


def test_lightrag_pilot_local_global_dual_and_relations_none():
    """AC1, AC2, AC3: local, global, dual RRF (k_rrf=60) modes and deterministic relations=None extraction."""
    docs, relations = _corpus_and_relations()
    pilot = LightRAGPilot.from_documents(docs, relations=relations)
    ctx = {"acl_groups": ["eng"]}

    local_docs = pilot.retrieve("Project Apollo", mode="local", top_k=5, user_context=ctx)
    assert len(local_docs) >= 1
    assert all(d.metadata["retrieval_level"] == "local" for d in local_docs)
    assert all("relevance_score" in d.metadata for d in local_docs)

    global_docs = pilot.retrieve("governance compliance", mode="global", top_k=5, user_context=ctx)
    assert len(global_docs) >= 1
    assert global_docs[0].metadata["doc_id"] == "doc_3"
    assert global_docs[0].metadata["retrieval_level"] == "global"

    # Multi-hop bridge: Project Apollo -> Qdrant Hybrid RRF -> Atlas Gatekeeper (doc_1 & doc_2 & doc_3)
    dual_docs = pilot.retrieve("Project Apollo Atlas Gatekeeper", mode="dual", top_k=5, user_context=ctx)
    dual_ids = [d.metadata["doc_id"] for d in dual_docs]
    assert "doc_1" in dual_ids
    assert "doc_2" in dual_ids
    assert all(d.metadata["retrieval_level"] == "dual" for d in dual_docs)

    # relations=None deterministic extraction
    auto_pilot = LightRAGPilot.from_documents(docs, relations=None)
    auto_docs = auto_pilot.retrieve("Project Apollo", mode="local", top_k=5, user_context=ctx)
    assert any(d.metadata["doc_id"] == "doc_1" for d in auto_docs)


def test_lightrag_pilot_fail_closed_status_and_acl():
    """AC4: Unconditional status=='INDEXED' and fail-closed acl_groups filtering."""
    docs, relations = _corpus_and_relations()
    pilot = LightRAGPilot.from_documents(docs, relations=relations)

    # user_context={"acl_groups": ["eng"]} admits only eng + public with status==INDEXED and non-empty acl_groups
    eng_ids = {d.metadata["doc_id"] for d in pilot.retrieve("Project Apollo", mode="dual", top_k=10, user_context={"acl_groups": ["eng"]})}
    assert "doc_1" in eng_ids
    assert "doc_2" in eng_ids
    assert "doc_hr" not in eng_ids
    assert "doc_quarantined" not in eng_ids
    assert "doc_no_status" not in eng_ids
    assert "doc_no_acl" not in eng_ids

    # user_context=None or {} admits ONLY "public" with status==INDEXED
    for empty_ctx in (None, {}, {"acl_groups": []}):
        pub_ids = {d.metadata["doc_id"] for d in pilot.retrieve("Project Apollo", mode="dual", top_k=10, user_context=empty_ctx)}
        assert "doc_2" in pub_ids
        assert "doc_1" not in pub_ids
        assert "doc_hr" not in pub_ids
        assert "doc_quarantined" not in pub_ids
        assert "doc_no_status" not in pub_ids
        assert "doc_no_acl" not in pub_ids


def test_document_retriever_search_graph_legacy_dual_and_fallbacks():
    """AC5, AC6, AC7: legacy equivalence, constructor wiring, fused ACL/status gate, and None fallbacks."""
    from handler.tools.document_retriever import DocumentRetriever

    docs, relations = _corpus_and_relations()
    pilot = LightRAGPilot.from_documents(docs, relations=relations)

    # Helper returning a mix of authorized, quarantined, and unauthorized docs
    helper = MagicMock()
    helper.find_related_chunks.return_value = [
        Document(page_content="Helper OK", metadata={"doc_id": "doc_h_ok", "status": "INDEXED", "acl_groups": ["eng"]}),
        Document(page_content="Helper Quarantined", metadata={"doc_id": "doc_h_q", "status": "QUARANTINED", "acl_groups": ["eng"]}),
        Document(page_content="Helper HR", metadata={"doc_id": "doc_h_hr", "status": "INDEXED", "acl_groups": ["hr"]}),
    ]

    retriever = DocumentRetriever.__new__(DocumentRetriever)
    retriever.logger = MagicMock()
    retriever.graph_store_helper = helper
    retriever.lightrag_pilot = pilot

    # AC5: default mode="legacy" preserves exact graph_store_helper wrapper behavior
    legacy_out = retriever.search_graph("Project Apollo", max_documents=5)
    assert len(legacy_out) == 3
    assert all("relevance_score" in d.metadata for d in legacy_out)

    # AC6: mode="dual" fuses helper + pilot and filters BOTH through fail-closed status + acl_groups
    dual_out = retriever.search_graph("Project Apollo", max_documents=5, mode="dual", user_context={"acl_groups": ["eng"]})
    dual_ids = {d.metadata["doc_id"] for d in dual_out}
    assert "doc_h_ok" in dual_ids
    assert "doc_1" in dual_ids
    assert "doc_h_q" not in dual_ids
    assert "doc_h_hr" not in dual_ids

    # AC7: pilot=None fallback preserves helper relevance_score (0.75, not RRF 0.0164) and filters ACL
    retriever.lightrag_pilot = None
    fallback_out = retriever.search_graph("Project Apollo", max_documents=5, mode="dual", user_context={"acl_groups": ["eng"]})
    assert [d.metadata["doc_id"] for d in fallback_out] == ["doc_h_ok"]
    assert fallback_out[0].metadata["relevance_score"] == 0.75

    # Invalid mode raises ValueError
    import pytest
    with pytest.raises(ValueError, match="Unsupported search_graph mode"):
        retriever.search_graph("Project Apollo", mode="duall")
    with pytest.raises(ValueError, match="Unsupported LightRAGPilot mode"):
        pilot.retrieve("Project Apollo", mode="duall")

    # Exception in find_related_chunks is swallowed to []
    failing_helper = MagicMock()
    failing_helper.find_related_chunks.side_effect = RuntimeError("Neo4j down")
    retriever.graph_store_helper = failing_helper
    assert retriever.search_graph("Project Apollo", max_documents=5) == []

    # top_k=0 returns []
    from handler.tools.lightrag_pilot import rrf_fuse
    assert rrf_fuse([docs], k_rrf=60, top_k=0) == []

    retriever.graph_store_helper = None
    assert retriever.search_graph("Project Apollo", max_documents=5, mode="dual") == []
    assert retriever.search_graph("Project Apollo", max_documents=5) == []

    # Constructor accepts lightrag_pilot kwarg
    from unittest.mock import patch

    cfg = MagicMock()
    cfg.get_query_config.return_value = False
    with (
        patch("handler.tools.document_retriever.QueryExpander"),
        patch("handler.tools.document_retriever.HypotheticalAnswerGenerator"),
    ):
        wired = DocumentRetriever(cfg, lightrag_pilot=pilot)
    assert wired.lightrag_pilot is pilot


def test_graph_vs_vector_benchmark_regression_guard():
    """AC8, AC9: Multi-hop golden-set benchmark computes Recall@top_k & MRR and graph_hybrid beats vector_only."""
    from eval.graph_vs_vector_benchmark import run_graph_vs_vector_benchmark

    report = run_graph_vs_vector_benchmark(top_k=5, k_rrf=60)
    assert report["top_k"] == 5
    assert report["k_rrf"] == 60
    assert report["mode"] == "regression_guard"
    assert report["passed"] is True
    assert report["graph_hybrid"]["recall_at_k"] > report["vector_only"]["recall_at_k"]
    assert report["graph_hybrid"]["mrr"] > report["vector_only"]["mrr"]

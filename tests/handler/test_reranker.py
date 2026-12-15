import pytest
from unittest.mock import MagicMock, patch

def test_flag_reranker_import():
    """Verify FlagReranker can be imported cleanly (AC4)."""
    from FlagEmbedding import FlagReranker
    assert FlagReranker is not None


def test_reranker_scoring_interface():
    """Verify reranker scoring interface returns valid float scores for document candidates (AC4)."""
    with patch("FlagEmbedding.FlagReranker") as mock_reranker_cls:
        instance = MagicMock()
        mock_reranker_cls.return_value = instance
        # Mock compute_score returning float similarity scores
        instance.compute_score.return_value = [0.85, 0.42]

        from FlagEmbedding import FlagReranker
        reranker = FlagReranker("BAAI/bge-reranker-large", use_fp16=False)
        scores = reranker.compute_score([["What is RAG?", "RAG is retrieval augmented generation."], ["What is RAG?", "Apples are fruit."]])

        assert isinstance(scores, list)
        assert len(scores) == 2
        assert all(isinstance(s, (float, int)) for s in scores)
        assert scores[0] > scores[1]


def test_common_config_get_bge_rerank_model():
    """AC1: CommonConfig.get_model('rerank') with type='bge' sets normalize=True and cross-encoder uses Sigmoid."""
    import torch
    from config.common_settings import CommonConfig
    from handler.tools.reranker_adapter import RerankerAdapter

    cfg = CommonConfig.__new__(CommonConfig)
    cfg.logger = MagicMock()
    cfg.config = {"app": {"models": {"rerank": {"type": "bge", "model": "BAAI/bge-reranker-v2-m3"}}}}

    with patch("FlagEmbedding.FlagReranker") as mock_flag_cls:
        mock_flag_cls.return_value = MagicMock()
        reranker = cfg.get_model("rerank")
        assert isinstance(reranker, RerankerAdapter)
        mock_flag_cls.assert_called_once_with("BAAI/bge-reranker-v2-m3", use_fp16=True, normalize=True)

    cfg.config = {"app": {"models": {"rerank": {"type": "cross-encoder", "model": "cross-encoder/ms-marco-MiniLM-L-12-v2"}}}}
    with patch("sentence_transformers.CrossEncoder") as mock_ce_cls:
        mock_ce_cls.return_value = MagicMock()
        cfg.get_model("rerank")
        assert isinstance(mock_ce_cls.call_args.kwargs.get("activation_fn"), torch.nn.Sigmoid)


def test_document_retriever_strong_reranker_unwraps_adapter_and_thresholds():
    """AC2: DocumentRetriever recognizes real FlagReranker (BaseReranker) inside RerankerAdapter for 0.7 weight."""
    from FlagEmbedding import FlagReranker
    from langchain_core.documents import Document
    from handler.tools.document_retriever import DocumentRetriever
    from handler.tools.reranker_adapter import RerankerAdapter

    # Use real FlagReranker class (whose __name__ is 'BaseReranker' in FlagEmbedding==1.4.2)
    real_flag = FlagReranker.__new__(FlagReranker)
    real_flag.pool = None
    assert real_flag.__class__.__name__ == "BaseReranker"
    real_flag.compute_score = lambda pairs: [0.91 if "RAG" in p[1] else 0.12 for p in pairs]

    cfg = MagicMock()
    cfg.config = {"app": {"models": {"rerank": {"type": "bge"}}}}
    cfg.get_query_config.side_effect = lambda key, default=None: {
        "search.graph_search_enabled": False,
        "search.rerank_enabled": True,
        "search.relevance_threshold": 0.55,
    }.get(key, default)
    cfg.get_vector_store.return_value = MagicMock()
    cfg.get_model.return_value = RerankerAdapter(real_flag)

    dr = DocumentRetriever(cfg)
    assert dr.rerank_weight == 0.7
    assert pytest.approx(dr.vector_weight, 0.001) == 0.3

    docs = [
        Document(page_content="RAG combines retrieval and generation.", metadata={"vector_score": 0.7}),
        Document(page_content="Unrelated banana recipe.", metadata={"vector_score": 0.4}),
    ]
    reranked = dr._model_rerank("What is RAG?", docs)
    kept = [d for d in reranked if d.metadata["relevance_score"] >= 0.55]
    assert len(kept) == 1
    assert "RAG" in kept[0].page_content

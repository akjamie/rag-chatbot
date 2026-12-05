"""Tests for DocumentRetriever tool constructor wiring and QueryExpander logger initialization."""

from unittest.mock import MagicMock

from langchain_core.messages import AIMessage

from handler.tools.document_retriever import DocumentRetriever


def test_document_retriever_initializes_query_expander_and_hypothetical_generator():
    """AC1: DocumentRetriever(config) wires QueryExpander(llm, config) and HypotheticalAnswerGenerator(config)."""
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = AIMessage(content="alt query 1\nalt query 2")

    cfg = MagicMock()
    cfg.get_model.side_effect = lambda name: mock_llm if name == "chatllm" else None
    cfg.get_vector_store.return_value = MagicMock()
    cfg.get_nlp_spacy.return_value = MagicMock()
    cfg.get_query_config.side_effect = lambda key, default=None: default

    retriever = DocumentRetriever(cfg)
    assert retriever.hypothetical_generator.llm is mock_llm
    assert retriever.query_expander.logger is not None
    assert retriever.query_expander.run("test query") == ["alt query 1", "alt query 2"]

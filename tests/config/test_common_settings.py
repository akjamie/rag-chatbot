import pytest
from unittest.mock import patch
from config.common_settings import CommonConfig
import os

SAMPLE_CONFIG = """
app:
  models:
    llm:
      type: ollama
      model: qwen2.5
      temperature: 0.7
      max_tokens: 2000
    embedding:
      type: huggingface
      model: sentence-transformers/all-mpnet-base-v2
  query_agent:
    search:
      top_k: 10
      relevance_threshold: 0.7
      rerank_enabled: true
      max_retries: 1
      web_search_enabled: false
    hallucination:
      high_risk: 0.6
      medium_risk: 0.8
    metrics:
      enabled: true
      log_level: INFO
      store_in_db: true
    output:
      generate_suggested_documents: true
"""

@pytest.fixture
def mock_logger(monkeypatch):
    """Mock logger to avoid metadata formatting error"""
    class MockLogger:
        def info(self, msg, *args, **kwargs):
            pass
        def error(self, msg, *args, **kwargs):
            pass
        def debug(self, msg, *args, **kwargs):
            pass
        def warning(self, msg, *args, **kwargs):
            pass
    
    monkeypatch.setattr('config.common_settings.logger', MockLogger())

def test_get_query_config(common_config):
    config = common_config.get_query_config()
    assert isinstance(config, dict)
    assert "search" in config
    assert config["search"]["rerank_enabled"] is True

def test_config_initialization_with_valid_file(tmp_path, monkeypatch, mock_logger):
    # Create config file
    config_file = tmp_path / "app.yaml"
    config_file.write_text(SAMPLE_CONFIG)
    
    # Patch BASE_DIR
    monkeypatch.setattr('config.common_settings.BASE_DIR', str(tmp_path))
    
    # Use leading slash to match implementation
    config = CommonConfig(config_path="/app.yaml")
    assert config is not None
    assert isinstance(config.get_query_config(), dict)

@pytest.mark.usefixtures("mock_logger")
def test_get_model_config(common_config):
    model = common_config.get_model("llm")
    assert model is not None


def test_get_vector_store_uses_existing_collection_for_retrieval(monkeypatch):
    """AC3: Retrieval uses rag_docs_bge_m3 with vector_name='dense' on hybrid collections, and isForCache=True is safe."""
    from unittest.mock import MagicMock

    monkeypatch.setenv("QDRANT_URL", "http://127.0.0.1:6333")
    monkeypatch.setenv("QDRANT_API_KEY", "test-key")

    cfg = CommonConfig()
    assert cfg.config["app"]["models"]["embedding"]["model"] == "BAAI/bge-m3"
    assert cfg.config["app"]["embedding"]["vector_store"]["collection_name"] == "rag_docs_bge_m3"
    assert cfg.config["app"]["embedding"]["vector_store"]["cache_collection_name"] == "response_cache_bge_m3"

    cfg.get_model = MagicMock(return_value=MagicMock())
    hybrid_info = MagicMock()
    hybrid_info.config.params.vectors = {"dense": MagicMock()}

    with patch("qdrant_client.QdrantClient") as mock_qclient_cls, \
         patch("langchain_qdrant.QdrantVectorStore.from_existing_collection") as mock_existing, \
         patch("langchain_qdrant.QdrantVectorStore.from_documents") as mock_from_docs:
        mock_qclient_cls.return_value.get_collection.return_value = hybrid_info
        mock_existing.return_value = MagicMock()
        mock_from_docs.return_value = MagicMock()

        cfg.get_vector_store(isForCache=False)
        assert mock_existing.call_args.kwargs["collection_name"] == "rag_docs_bge_m3"
        assert mock_existing.call_args.kwargs["vector_name"] == "dense"

        # isForCache=True must not raise KeyError when app.query_agent.cache is absent
        cfg.get_vector_store(isForCache=True)
        mock_from_docs.assert_called_once()


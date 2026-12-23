"""Unit tests for HuggingFace TEI HTTP client adapters."""

from unittest.mock import MagicMock, patch

from config.common_settings import CommonConfig
from handler.tools.reranker_adapter import RerankerAdapter
from utils.remote_inference import RemoteEmbeddingClient, RemoteRerankerClient


def _mock_httpx_response(payload):
    resp = MagicMock()
    resp.json.return_value = payload
    resp.raise_for_status.return_value = None
    return resp


def test_tei_embedding_client_contract():
    client = RemoteEmbeddingClient("http://127.0.0.1:8002/", model_name="BAAI/bge-m3", timeout=5.0)
    mock_http = MagicMock()
    mock_http.post.return_value = _mock_httpx_response([[0.1, 0.2], [0.3, 0.4]])
    mock_http.__enter__.return_value = mock_http

    with patch("utils.remote_inference.httpx.Client", return_value=mock_http):
        vecs = client.embed_documents(["hello", "world"])
    assert vecs == [[0.1, 0.2], [0.3, 0.4]]
    mock_http.post.assert_called_once_with(
        "http://127.0.0.1:8002/embed",
        json={"inputs": ["hello", "world"], "normalize": True},
    )

    mock_http.post.return_value = _mock_httpx_response([[0.5, 0.6]])
    with patch("utils.remote_inference.httpx.Client", return_value=mock_http):
        qvec = client.embed_query("query")
    assert qvec == [0.5, 0.6]


def test_tei_reranker_client_reorders_by_input_index():
    client = RemoteRerankerClient("http://127.0.0.1:8003", model_name="BAAI/bge-reranker-v2-m3")
    adapter = RerankerAdapter(client)
    mock_http = MagicMock()
    # TEI returns items sorted descending by score; verify we scatter back to input order.
    mock_http.post.return_value = _mock_httpx_response(
        [{"index": 1, "score": 0.95}, {"index": 0, "score": 0.12}]
    )
    mock_http.__enter__.return_value = mock_http

    with patch("utils.remote_inference.httpx.Client", return_value=mock_http):
        scores = adapter.compute_score("rag", ["doc a", "doc b"])
    assert scores == [0.12, 0.95]
    mock_http.post.assert_called_once_with(
        "http://127.0.0.1:8003/rerank",
        json={"query": "rag", "texts": ["doc a", "doc b"], "truncate": True},
    )


def test_common_config_switches_to_tei_clients(monkeypatch):
    monkeypatch.setenv("EMBEDDING_SERVICE_URL", "http://127.0.0.1:8002")
    monkeypatch.setenv("RERANK_SERVICE_URL", "http://127.0.0.1:8003")

    cfg = CommonConfig()
    embedder = cfg._get_embedding_model()
    reranker = cfg._get_rerank_model()

    assert isinstance(embedder, RemoteEmbeddingClient)
    assert embedder.base_url == "http://127.0.0.1:8002"
    assert isinstance(reranker, RerankerAdapter)
    assert isinstance(reranker.backend, RemoteRerankerClient)
    assert reranker.backend.base_url == "http://127.0.0.1:8003"

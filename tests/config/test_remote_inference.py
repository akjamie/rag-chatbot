"""Unit tests for the standalone BGE-M3 inference service and HTTP client adapters."""

from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from config.common_settings import CommonConfig
from handler.tools.reranker_adapter import RerankerAdapter
from services.inference import app as inference_app
from utils.remote_inference import RemoteEmbeddingClient, RemoteRerankerClient


def _mock_httpx_response(payload: dict):
    resp = MagicMock()
    resp.json.return_value = payload
    resp.raise_for_status.return_value = None
    return resp


def test_remote_embedding_client_contract():
    client = RemoteEmbeddingClient("http://127.0.0.1:8002/", model_name="BAAI/bge-m3", timeout=5.0)
    mock_http = MagicMock()
    mock_http.post.return_value = _mock_httpx_response({"embeddings": [[0.1, 0.2], [0.3, 0.4]]})
    mock_http.__enter__.return_value = mock_http

    with patch("utils.remote_inference.httpx.Client", return_value=mock_http):
        vecs = client.embed_documents(["hello", "world"])
    assert vecs == [[0.1, 0.2], [0.3, 0.4]]
    mock_http.post.assert_called_once_with(
        "http://127.0.0.1:8002/embed",
        json={"texts": ["hello", "world"], "normalize": True},
    )

    mock_http.post.return_value = _mock_httpx_response({"embeddings": [[0.5, 0.6]]})
    with patch("utils.remote_inference.httpx.Client", return_value=mock_http):
        qvec = client.embed_query("query")
    assert qvec == [0.5, 0.6]


def test_remote_reranker_client_and_adapter_contract():
    client = RemoteRerankerClient("http://127.0.0.1:8002", model_name="BAAI/bge-reranker-v2-m3")
    adapter = RerankerAdapter(client)
    mock_http = MagicMock()
    mock_http.post.return_value = _mock_httpx_response({"scores": [0.92, 0.14]})
    mock_http.__enter__.return_value = mock_http

    with patch("utils.remote_inference.httpx.Client", return_value=mock_http):
        scores = adapter.compute_score("rag", ["doc a", "doc b"])
    assert scores == [0.92, 0.14]
    mock_http.post.assert_called_once_with(
        "http://127.0.0.1:8002/rerank",
        json={"query": "rag", "documents": ["doc a", "doc b"], "normalize": True},
    )


def test_common_config_switches_to_remote_clients(monkeypatch):
    monkeypatch.setenv("EMBEDDING_SERVICE_URL", "http://127.0.0.1:8002")
    monkeypatch.setenv("RERANK_SERVICE_URL", "http://127.0.0.1:8002")

    cfg = CommonConfig()
    embedder = cfg._get_embedding_model()
    reranker = cfg._get_rerank_model()

    assert isinstance(embedder, RemoteEmbeddingClient)
    assert embedder.base_url == "http://127.0.0.1:8002"
    assert isinstance(reranker, RerankerAdapter)
    assert isinstance(reranker.backend, RemoteRerankerClient)


def test_inference_service_endpoints():
    fake_embedder = MagicMock()
    fake_embedder.embed_documents.return_value = [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]

    fake_reranker = MagicMock()
    fake_reranker.compute_score.return_value = [0.88, 0.21]

    client = TestClient(inference_app.app)
    with patch("services.inference.app._load_embedding_model", return_value=fake_embedder), \
         patch("services.inference.app._load_rerank_model", return_value=fake_reranker):
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        embed_resp = client.post("/embed", json={"texts": ["a", "b"], "normalize": True})
        assert embed_resp.status_code == 200
        assert embed_resp.json()["dim"] == 3
        assert len(embed_resp.json()["embeddings"]) == 2

        rerank_resp = client.post(
            "/rerank",
            json={"query": "q", "documents": ["d1", "d2"], "normalize": True},
        )
        assert rerank_resp.status_code == 200
        assert rerank_resp.json()["scores"] == [0.88, 0.21]

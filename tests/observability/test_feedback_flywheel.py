"""Unit tests for the feature-flagged Knowledge Gap Flywheel MVP."""

from unittest.mock import MagicMock, patch

import pytest

from observability import feedback_flywheel as fw
from observability.feedback_flywheel import (
    gap_item_id,
    is_flywheel_enabled,
    normalize_query,
    record_feedback,
    record_gap,
    redact_text,
)


@pytest.fixture(autouse=True)
def _reset_ensured_datasets():
    fw._ENSURED_DATASETS.clear()


def _mock_http(status_code: int = 200, side_effect=None):
    mock_client = MagicMock()
    mock_client.__enter__.return_value = mock_client
    if side_effect is not None:
        mock_client.post.side_effect = side_effect
    else:
        resp = MagicMock()
        resp.status_code = status_code
        mock_client.post.return_value = resp
    return mock_client


def test_flywheel_enabled_by_default_and_can_be_disabled(monkeypatch):
    monkeypatch.delenv("LANGFUSE_FLYWHEEL_ENABLED", raising=False)
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-test")
    assert is_flywheel_enabled() is True

    monkeypatch.setenv("LANGFUSE_FLYWHEEL_ENABLED", "false")
    assert is_flywheel_enabled() is False

    with patch("observability.feedback_flywheel.httpx.Client") as mock_cls:
        assert record_feedback(request_id="r1", session_id="s1", query="hello", liked=False) is False
        assert record_gap(request_id="r1", session_id="s1", query="hello", reason="zero_docs") is False
        mock_cls.assert_not_called()


def test_l0_normalization_and_deterministic_id():
    assert normalize_query("  如何配置   Langfuse？ ") == "如何配置 langfuse"
    assert normalize_query("如何配置 LANGFUSE?") == "如何配置 langfuse"
    assert gap_item_id("  如何配置   Langfuse？ ", "zero_docs") == gap_item_id(
        "如何配置 langfuse?", "zero_docs"
    )
    # Same query with different reasons shares one row ID; reasons merge in metadata.reasons[]
    assert gap_item_id("如何配置 langfuse", "zero_docs") == gap_item_id(
        "如何配置 langfuse", "thumbs_down"
    )


def test_pii_and_secret_redaction():
    raw = "contact alice@example.com or 13812345678 with key sk-abc1234567890xyz and Bearer abcdefghijklmnop"
    cleaned = redact_text(raw)
    assert "alice@example.com" not in cleaned
    assert "13812345678" not in cleaned
    assert "sk-abc1234567890xyz" not in cleaned
    assert "abcdefghijklmnop" not in cleaned
    assert "[EMAIL]" in cleaned
    assert "[PHONE]" in cleaned
    assert "[REDACTED]" in cleaned

    long_text = "a" * 600
    assert len(redact_text(long_text, max_len=500)) == 503


def test_thumbs_up_sends_score_only(monkeypatch):
    monkeypatch.setenv("LANGFUSE_FLYWHEEL_ENABLED", "true")
    monkeypatch.setenv("LANGFUSE_FLYWHEEL_SYNC", "1")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-test")
    monkeypatch.setenv("LANGFUSE_BASE_URL", "http://localhost:3000")

    mock_client = _mock_http(200)
    with patch("observability.feedback_flywheel.httpx.Client", return_value=mock_client):
        assert record_feedback(request_id="req-1", session_id="s-1", query="hi", liked=True) is True

    assert mock_client.post.call_count == 1
    url = mock_client.post.call_args.args[0]
    payload = mock_client.post.call_args.kwargs["json"]
    assert url.endswith("/api/public/scores")
    assert payload["name"] == "user_feedback"
    assert payload["value"] == 1


def test_thumbs_down_sends_score_and_dataset_item(monkeypatch):
    monkeypatch.setenv("LANGFUSE_FLYWHEEL_ENABLED", "true")
    monkeypatch.setenv("LANGFUSE_FLYWHEEL_SYNC", "1")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-test")
    monkeypatch.setenv("LANGFUSE_BASE_URL", "http://localhost:3000")

    mock_client = _mock_http(200)
    get_resp = MagicMock()
    get_resp.status_code = 200
    get_resp.json.return_value = {"metadata": {"reasons": ["zero_docs"]}}
    mock_client.get.return_value = get_resp

    with patch("observability.feedback_flywheel.httpx.Client", return_value=mock_client):
        assert (
            record_feedback(
                request_id="req-2",
                session_id="s-1",
                query="email me bob@test.com",
                liked=False,
                user_role="user",
            )
            is True
        )

    assert mock_client.post.call_count == 3
    urls = [c.args[0] for c in mock_client.post.call_args_list]
    assert urls[0].endswith("/api/public/scores")
    assert urls[1].endswith("/api/public/datasets")
    assert urls[2].endswith("/api/public/dataset-items")
    item = mock_client.post.call_args_list[2].kwargs["json"]
    assert item["datasetName"] == "rag-knowledge-gaps"
    assert item["metadata"]["reason"] == "thumbs_down"
    assert item["metadata"]["reasons"] == ["zero_docs", "thumbs_down"]
    assert "bob@test.com" not in item["input"]["query"]
    assert "[EMAIL]" in item["input"]["query"]


def test_record_gap_zero_docs_and_silent_failure(monkeypatch):
    monkeypatch.setenv("LANGFUSE_FLYWHEEL_ENABLED", "true")
    monkeypatch.setenv("LANGFUSE_FLYWHEEL_SYNC", "1")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-test")
    monkeypatch.setenv("LANGFUSE_BASE_URL", "http://localhost:3000")

    mock_client = _mock_http(side_effect=RuntimeError("Langfuse down"))
    with patch("observability.feedback_flywheel.httpx.Client", return_value=mock_client):
        # Must never raise even when Langfuse is unreachable
        ok = record_gap(
            request_id="req-3",
            session_id="s-2",
            query="Qdrant root password?",
            reason="zero_docs",
            doc_count=0,
            language="en",
        )
    assert ok is True
    assert mock_client.post.call_count == 3

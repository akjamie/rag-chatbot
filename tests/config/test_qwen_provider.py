"""Tests for DashScope compatible-mode ChatQwenCompatible and CommonConfig Qwen wiring."""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage


def test_chat_qwen_compatible_sync_async_and_missing_key(monkeypatch):
    """AC1: ChatQwenCompatible supports sync invoke, async ainvoke, stop forwarding, and fails on missing key."""
    from utils.qwen_chat import ChatQwenCompatible

    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    model_no_key = ChatQwenCompatible(model="qwen3.8-flash")
    with pytest.raises(ValueError, match="DASHSCOPE_API_KEY"):
        model_no_key.invoke([HumanMessage(content="hi")])

    monkeypatch.setenv("DASHSCOPE_API_KEY", "test-dashscope-key")
    model = ChatQwenCompatible(model="qwen3.8-flash", temperature=0.5)

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {"choices": [{"message": {"role": "assistant", "content": "OK"}}]}

    with patch("utils.qwen_chat._get_sync_client") as mock_get_client:
        mock_client = MagicMock()
        mock_client.post.return_value = mock_resp
        mock_get_client.return_value = mock_client
        out = model.invoke([SystemMessage(content="sys"), HumanMessage(content="hi")], stop=["Observation:"])
        assert isinstance(out, AIMessage)
        assert out.content == "OK"
        _, kwargs = mock_client.post.call_args
        assert kwargs["json"]["model"] == "qwen3.8-flash"
        assert kwargs["json"]["enable_thinking"] is False
        assert kwargs["json"]["stop"] == ["Observation:"]
        assert kwargs["json"]["messages"] == [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "hi"},
        ]

    with patch("utils.qwen_chat.httpx.AsyncClient") as MockAsyncClient:
        async_client = MagicMock()
        async_client.post = AsyncMock(return_value=mock_resp)
        MockAsyncClient.return_value.__aenter__.return_value = async_client
        out_async = asyncio.run(model.ainvoke([HumanMessage(content="hello")]))
        assert isinstance(out_async, AIMessage)
        assert out_async.content == "OK"


def test_common_config_resolves_qwen3_8_flash(monkeypatch):
    """AC2: CommonConfig.get_model('llm'|'chatllm') returns ChatQwenCompatible(model='qwen3.8-flash')."""
    from config.common_settings import CommonConfig
    from utils.qwen_chat import ChatQwenCompatible

    monkeypatch.setenv("DASHSCOPE_API_KEY", "test-dashscope-key")
    cfg = CommonConfig()
    llm = cfg.get_model("llm")
    chatllm = cfg.get_model("chatllm")

    assert isinstance(llm, ChatQwenCompatible)
    assert isinstance(chatllm, ChatQwenCompatible)
    assert llm.model == "qwen3.8-flash"
    assert chatllm.model == "qwen3.8-flash"

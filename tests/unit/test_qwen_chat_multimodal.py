"""Unit tests for ChatQwenCompatible multimodal content preservation (AC1, AC2)."""

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from utils.qwen_chat import ChatQwenCompatible


def test_multimodal_human_message_preserves_image_url_blocks():
    model = ChatQwenCompatible(model="qwen3.8-flash", api_key="test-key")
    img_url = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
    msg = HumanMessage(
        content=[
            {"type": "text", "text": "What is in this screenshot?"},
            {"type": "image_url", "image_url": {"url": img_url}},
        ]
    )

    payload = model._build_payload([msg])

    assert len(payload["messages"]) == 1
    assert payload["messages"][0]["role"] == "user"
    content = payload["messages"][0]["content"]
    assert isinstance(content, list)
    assert len(content) == 2
    assert content[0] == {"type": "text", "text": "What is in this screenshot?"}
    assert content[1] == {"type": "image_url", "image_url": {"url": img_url}}


def test_plain_text_human_message_remains_unchanged():
    model = ChatQwenCompatible(model="qwen3.8-flash", api_key="test-key", temperature=0.5)
    msgs = [
        SystemMessage(content="You are helpful."),
        HumanMessage(content="Hello world"),
        AIMessage(content="Hi there!"),
    ]

    payload = model._build_payload(msgs)

    assert payload == {
        "model": "qwen3.8-flash",
        "messages": [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hello world"},
            {"role": "assistant", "content": "Hi there!"},
        ],
        "temperature": 0.5,
        "enable_thinking": False,
    }


def test_mixed_text_only_list_message_collapses_to_text():
    model = ChatQwenCompatible(model="qwen3.8-flash", api_key="test-key")
    msg = HumanMessage(content=[{"type": "text", "text": "Line 1"}, {"type": "text", "text": "Line 2"}])

    payload = model._build_payload([msg])

    assert payload["messages"][0]["content"] == "Line 1\nLine 2"

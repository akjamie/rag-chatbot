"""Lightweight LangChain BaseChatModel adapter for Alibaba DashScope compatible-mode Qwen models."""

import json
import os
from typing import Any, AsyncIterator, Dict, Iterator, List, Optional

import httpx
from langchain_core.callbacks import AsyncCallbackManagerForLLMRun, CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, HumanMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult

from utils.llm_content import extract_text_content


DEFAULT_DASHSCOPE_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"

# Shared sync HTTP client for connection pooling (avoids repeated TCP/TLS handshakes).
_SYNC_HTTP_CLIENT: Optional[httpx.Client] = None


def _get_sync_client(timeout: float) -> httpx.Client:
    global _SYNC_HTTP_CLIENT
    if _SYNC_HTTP_CLIENT is None or _SYNC_HTTP_CLIENT.is_closed:
        _SYNC_HTTP_CLIENT = httpx.Client(timeout=timeout)
    return _SYNC_HTTP_CLIENT


class ChatQwenCompatible(BaseChatModel):
    """LangChain chat model calling DashScope OpenAI-compatible /chat/completions via httpx."""

    model: str = "qwen3.8-flash"
    temperature: float = 0.85
    base_url: str = DEFAULT_DASHSCOPE_BASE_URL
    api_key: Optional[str] = None
    timeout: float = 60.0
    enable_thinking: bool = False

    @property
    def _llm_type(self) -> str:
        return "qwen-compatible"

    def _resolve_api_key(self) -> str:
        key = self.api_key or os.getenv("DASHSCOPE_API_KEY")
        if not key:
            raise ValueError("DASHSCOPE_API_KEY is not set in environment or model configuration.")
        return key

    def _resolve_endpoint(self) -> str:
        base = (os.getenv("DASHSCOPE_BASE_URL") or self.base_url or DEFAULT_DASHSCOPE_BASE_URL).rstrip("/")
        return f"{base}/chat/completions"

    def _build_payload(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        stream: bool = False,
    ) -> Dict[str, Any]:
        serialized = []
        for msg in messages:
            if isinstance(msg, SystemMessage):
                role = "system"
            elif isinstance(msg, AIMessage):
                role = "assistant"
            elif isinstance(msg, HumanMessage):
                role = "user"
            else:
                role = "user"
            if isinstance(msg, HumanMessage) and isinstance(msg.content, list) and any(
                isinstance(part, dict) and part.get("type") == "image_url" for part in msg.content
            ):
                content_payload: Any = [
                    part
                    for part in msg.content
                    if isinstance(part, dict) and part.get("type") in {"text", "image_url"}
                ]
            else:
                content_payload = extract_text_content(msg)
            serialized.append({"role": role, "content": content_payload})

        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": serialized,
            "temperature": self.temperature,
            "enable_thinking": self.enable_thinking,
        }
        if stop:
            payload["stop"] = stop
        if stream:
            payload["stream"] = True
        return payload

    def _parse_response(self, resp: httpx.Response) -> ChatResult:
        if resp.status_code >= 400:
            raise ValueError(f"DashScope API error ({resp.status_code}): {resp.text[:300]}")
        data = resp.json()
        choices = data.get("choices") or []
        content = ""
        if choices:
            message = choices[0].get("message") or {}
            content = extract_text_content(message.get("content", ""))
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=content))])

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        key = self._resolve_api_key()
        url = self._resolve_endpoint()
        payload = self._build_payload(messages, stop=stop, stream=False)
        headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
        resp = _get_sync_client(self.timeout).post(url, headers=headers, json=payload)
        return self._parse_response(resp)

    async def _agenerate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[AsyncCallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        key = self._resolve_api_key()
        url = self._resolve_endpoint()
        payload = self._build_payload(messages, stop=stop, stream=False)
        headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(url, headers=headers, json=payload)
        return self._parse_response(resp)

    def _stream(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        key = self._resolve_api_key()
        url = self._resolve_endpoint()
        payload = self._build_payload(messages, stop=stop, stream=True)
        headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
        with _get_sync_client(self.timeout).stream("POST", url, headers=headers, json=payload) as resp:
            if resp.status_code >= 400:
                body = resp.read().decode("utf-8", errors="replace")
                raise ValueError(f"DashScope API error ({resp.status_code}): {body[:300]}")
            for raw_line in resp.iter_lines():
                if not raw_line or not raw_line.startswith("data:"):
                    continue
                data_str = raw_line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    data = json.loads(data_str)
                except ValueError:
                    continue
                choices = data.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                text = delta.get("content") or ""
                if text:
                    chunk = ChatGenerationChunk(message=AIMessageChunk(content=text))
                    if run_manager:
                        run_manager.on_llm_new_token(text, chunk=chunk)
                    yield chunk

    async def _astream(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[AsyncCallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        key = self._resolve_api_key()
        url = self._resolve_endpoint()
        payload = self._build_payload(messages, stop=stop, stream=True)
        headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            async with client.stream("POST", url, headers=headers, json=payload) as resp:
                if resp.status_code >= 400:
                    body = (await resp.aread()).decode("utf-8", errors="replace")
                    raise ValueError(f"DashScope API error ({resp.status_code}): {body[:300]}")
                async for raw_line in resp.aiter_lines():
                    if not raw_line or not raw_line.startswith("data:"):
                        continue
                    data_str = raw_line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        data = json.loads(data_str)
                    except ValueError:
                        continue
                    choices = data.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}
                    text = delta.get("content") or ""
                    if text:
                        chunk = ChatGenerationChunk(message=AIMessageChunk(content=text))
                        if run_manager:
                            await run_manager.on_llm_new_token(text, chunk=chunk)
                        yield chunk

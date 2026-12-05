"""Utilities for normalizing LangChain AIMessage / Gemini list content blocks into plain text."""

from __future__ import annotations

from typing import Any, List


def extract_text_content(value: Any) -> str:
    """Extract plain text from an AIMessage, string, dict, or list of content blocks."""
    if hasattr(value, "content"):
        value = getattr(value, "content")

    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        if value.get("type") == "thinking":
            return ""
        text = value.get("text")
        if text is not None:
            return str(text)
        content = value.get("content")
        return "" if content is None else str(content)
    if isinstance(value, (list, tuple)):
        parts: List[str] = []
        for item in value:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                block_type = item.get("type")
                if block_type == "thinking":
                    continue
                if "text" in item and item["text"] is not None:
                    parts.append(str(item["text"]))
                elif block_type in (None, "text") and item.get("content") is not None:
                    parts.append(str(item["content"]))
        return "".join(parts)
    return str(value)

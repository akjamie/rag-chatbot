"""Verify ReActAgent async tool wrapper yields trace frames without blocking the event loop."""

from __future__ import annotations

import asyncio
import time
import pytest

from handler.agent.react_agent import ReActAgent
from handler.trace import emit_trace, reset_trace_context, set_trace_context


@pytest.mark.anyio
async def test_traced_async_tool_preserves_context_and_streams_nonblocking():
    events = []

    def sync_slow_tool(query: str = ""):
        time.sleep(0.08)
        return {"query": query, "ok": True}

    traced_sync = ReActAgent._traced_tool(sync_slow_tool, "document_retriever")
    traced_async = ReActAgent._traced_async_tool(traced_sync)

    token = set_trace_context(lambda f: events.append(f), "trace-1", "req-1")
    try:
        task = asyncio.create_task(traced_async(query="acme"))
        # Yield control so start frame is emitted before the 80ms sleep completes
        await asyncio.sleep(0.02)
        assert any(e["node"] == "retriever" and e["phase"] == "start" for e in events)
        result = await task
        assert result == {"query": "acme", "ok": True}
        assert any(e["node"] == "retriever" and e["phase"] == "end" for e in events)
    finally:
        reset_trace_context(token)


def test_status_for_trace_frame_maps_attachment_reader_before_retriever():
    """Verify attachment_reader maps to reading_attachment ahead of retriever matching."""
    from pathlib import Path

    source = Path("handler/generic_query_handler.py").read_text(encoding="utf-8")
    att_idx = source.find('if "attachment_reader" in node:')
    ret_idx = source.find('if "document_retriever" in node or "retriever" in node:')
    assert att_idx != -1 and ret_idx != -1
    assert att_idx < ret_idx
    assert '"step": "reading_attachment"' in source

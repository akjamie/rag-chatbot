"""Opt-in, redacted ``trace.v1`` telemetry shared by the streaming handler and tools.

The trace callback is propagated with :mod:`contextvars` so tools executed inside
``asyncio.to_thread`` / agent executors can emit frames without changing the
``BaseTool.run`` contract.
"""

import re
import time
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Callable, Dict, Optional, Tuple

SCHEMA_VERSION = "trace.v1"
MAX_STRING_LENGTH = 500
MAX_LIST_ITEMS = 20
REDACTED = "[REDACTED]"

_SECRET_KEY_RE = re.compile(
    r"(authorization|api[_-]?key|access[_-]?token|refresh[_-]?token|token|password|secret|credential)",
    re.IGNORECASE,
)
_ASSIGNED_SECRET_RE = re.compile(
    r"(?i)\b(api[_-]?key|access[_-]?token|refresh[_-]?token|token|password|secret)\s*[=:]\s*[^\s,;&]+"
)
_BEARER_RE = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]+")
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_PHONE_RE = re.compile(r"(?<!\d)(?:\+?\d[\d\s().-]{7,}\d)(?!\d)")

_trace_callback: ContextVar[Optional[Callable[[Dict[str, Any]], None]]] = ContextVar(
    "trace_callback", default=None
)
_trace_identity: ContextVar[Dict[str, Optional[str]]] = ContextVar("trace_identity", default={})


def set_trace_context(
    callback: Callable[[Dict[str, Any]], None],
    trace_id: str,
    request_id: Optional[str] = None,
) -> Tuple[Any, Any]:
    """Bind an emit callback + per-turn identity to the current context."""
    return (
        _trace_callback.set(callback),
        _trace_identity.set({"trace_id": trace_id, "request_id": request_id}),
    )


def reset_trace_context(tokens: Tuple[Any, Any]) -> None:
    callback_token, identity_token = tokens
    _trace_callback.reset(callback_token)
    _trace_identity.reset(identity_token)


def trace_callback_active() -> bool:
    return _trace_callback.get() is not None


def _redact_string(value: str) -> str:
    value = _ASSIGNED_SECRET_RE.sub(lambda m: f"{m.group(1)}={REDACTED}", value)
    value = _BEARER_RE.sub(f"Bearer {REDACTED}", value)
    value = _EMAIL_RE.sub(REDACTED, value)
    value = _PHONE_RE.sub(REDACTED, value)
    return value[:MAX_STRING_LENGTH]


def sanitize_trace_payload(value: Any, _depth: int = 0) -> Any:
    """Recursively redact secrets/PII and bound payload size for trace frames."""
    if _depth > 6:
        return "[TRUNCATED]"
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return _redact_string(value)
    if isinstance(value, dict):
        sanitized: Dict[str, Any] = {}
        for key, item in value.items():
            key_str = str(key)
            if _SECRET_KEY_RE.search(key_str):
                sanitized[key_str] = REDACTED
            else:
                sanitized[key_str] = sanitize_trace_payload(item, _depth + 1)
        return sanitized
    if isinstance(value, (list, tuple, set)):
        items = list(value)
        sanitized_items = [sanitize_trace_payload(item, _depth + 1) for item in items[:MAX_LIST_ITEMS]]
        if len(items) > MAX_LIST_ITEMS:
            sanitized_items.append("[TRUNCATED]")
        return sanitized_items

    page_content = getattr(value, "page_content", None)
    if page_content is not None:  # LangChain Document-like
        return {
            "page_content": _redact_string(str(page_content)),
            "metadata": sanitize_trace_payload(getattr(value, "metadata", {}) or {}, _depth + 1),
        }
    if hasattr(value, "to_dict"):
        try:
            return sanitize_trace_payload(value.to_dict(), _depth + 1)
        except Exception:
            pass
    return _redact_string(str(value))


def build_trace_frame(
    node: str,
    phase: str,
    *,
    model: Optional[str] = None,
    tool: Optional[str] = None,
    input: Any = None,
    output: Any = None,
    duration_ms: int = 0,
    trace_id: Optional[str] = None,
    request_id: Optional[str] = None,
) -> Dict[str, Any]:
    identity = _trace_identity.get() or {}
    return {
        "schema_version": SCHEMA_VERSION,
        "trace_id": trace_id or identity.get("trace_id") or "",
        "node": node,
        "phase": phase,
        "model": model,
        "tool": tool,
        "input": sanitize_trace_payload(input if input is not None else {}),
        "output": sanitize_trace_payload(output if output is not None else {}),
        "duration_ms": int(duration_ms or 0),
        "request_id": request_id if request_id is not None else identity.get("request_id"),
    }


def emit_trace(
    node: str,
    phase: str,
    *,
    model: Optional[str] = None,
    tool: Optional[str] = None,
    input: Any = None,
    output: Any = None,
    duration_ms: int = 0,
) -> Optional[Dict[str, Any]]:
    """Emit a trace frame when a callback is active; otherwise no-op."""
    callback = _trace_callback.get()
    if callback is None:
        return None
    frame = build_trace_frame(
        node,
        phase,
        model=model,
        tool=tool,
        input=input,
        output=output,
        duration_ms=duration_ms,
    )
    try:
        callback(frame)
    except Exception:
        # Telemetry must never break request handling.
        pass
    return frame


def elapsed_ms(start: float) -> int:
    return int((time.perf_counter() - start) * 1000)


@contextmanager
def trace_span(
    node: str,
    *,
    model: Optional[str] = None,
    tool: Optional[str] = None,
    input: Any = None,
):
    """Emit start/end/error frames around a block (no-op without a callback)."""
    if not trace_callback_active():
        yield
        return

    start = time.perf_counter()
    emit_trace(node, "start", model=model, tool=tool, input=input)
    try:
        yield
    except Exception as exc:
        emit_trace(
            node,
            "error",
            model=model,
            tool=tool,
            output={"error_type": type(exc).__name__, "error_message": str(exc)},
            duration_ms=elapsed_ms(start),
        )
        raise
    else:
        emit_trace(node, "end", model=model, tool=tool, duration_ms=elapsed_ms(start))

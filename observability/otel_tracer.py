import atexit
import base64
from collections import deque
from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import json
import os
import queue
import threading
import time
import urllib.request
import uuid
from typing import Any, Dict, List, Optional

from opentelemetry import trace

from utils.logging_util import logger

_SENSITIVE_KEYS = {"password", "token", "secret", "api_key", "authorization", "cookie"}
# Per-request OTel context stored in ContextVars so nested `with tracer.trace_span(...)`
# calls automatically share the same traceId and wire parentSpanId into a single waterfall tree.
_ACTIVE_TRACE_ID: ContextVar[Optional[str]] = ContextVar("_rag_active_trace_id", default=None)
_ACTIVE_SPAN_ID: ContextVar[Optional[str]] = ContextVar("_rag_active_span_id", default=None)
_ACTIVE_TRACE_META: ContextVar[Optional[Dict[str, Any]]] = ContextVar("_rag_active_trace_meta", default=None)


def trace_id_for_request(request_id: Optional[str]) -> str:
    """Derive a deterministic 32-hex OTel traceId from request_id so feedback scores link cleanly."""
    rid = str(request_id or "").strip()
    if not rid:
        return uuid.uuid4().hex
    return hashlib.sha256(rid.encode("utf-8")).hexdigest()[:32]


def _infer_observation_type(span_name: str) -> str:
    """Map internal span names to Langfuse v3 observation types so UI renders icons/tokens properly."""
    low = (span_name or "").lower()
    if any(k in low for k in ("generate", "llm", "completion", "chat_model")):
        return "generation"
    if "retrieve" in low:
        return "retriever"
    if any(k in low for k in ("rerank", "grade", "critic", "eval")):
        return "evaluator"
    if any(k in low for k in ("route", "router")):
        return "chain"
    if any(k in low for k in ("stream", "agent", "langgraph", "react")):
        return "agent"
    return "span"


def _truncate_value(val: Any, max_len: int = 2000) -> Any:
    if isinstance(val, (dict, list)):
        try:
            text = json.dumps(val, ensure_ascii=False, default=str)
        except Exception:
            text = str(val)
        return text[:max_len] + ("...[truncated]" if len(text) > max_len else "")
    if isinstance(val, str) and len(val) > max_len:
        return val[:max_len] + "...[truncated]"
    return val


def _sanitize_attributes(attrs: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Strip sensitive/PII keys and coerce values to OTel-safe primitives."""
    if not attrs:
        return {}
    clean: Dict[str, Any] = {}
    for k, v in attrs.items():
        if any(s in str(k).lower() for s in _SENSITIVE_KEYS):
            continue
        if isinstance(v, (str, bool, int, float)):
            clean[k] = _truncate_value(v) if isinstance(v, str) else v
        elif isinstance(v, (list, tuple)):
            clean[k] = [str(item)[:200] for item in v[:20]]
        elif isinstance(v, dict):
            clean[k] = _truncate_value(v)
        elif v is not None:
            clean[k] = _truncate_value(str(v))
    return clean


def normalize_providers(providers: Any) -> List[str]:
    """Normalize observability.providers config into ['langfuse'], ['langsmith'], both, or []."""
    if not providers:
        env_val = os.getenv("OBSERVABILITY_PROVIDERS", "none")
        providers = [p.strip() for p in env_val.split(",") if p.strip()]
    elif isinstance(providers, str):
        providers = [p.strip() for p in providers.split(",") if p.strip()]
    elif not isinstance(providers, (list, tuple, set)):
        return []

    normalized: List[str] = []
    for p in providers:
        low = str(p).lower().strip()
        if low == "none":
            return []
        if low == "both":
            return ["langfuse", "langsmith"]
        if low in ("langfuse", "langsmith") and low not in normalized:
            normalized.append(low)
    return normalized


class _SpanProxy:
    """Forwards set_attribute / set_input / set_output calls to both OTel span and exported record."""

    def __init__(self, span: Any, attrs_out: Dict[str, Any]):
        self._span = span
        self._attrs_out = attrs_out

    def set_attribute(self, key: str, value: Any) -> None:
        sanitized = _sanitize_attributes({key: value})
        if not sanitized:
            return
        clean_val = sanitized[key]
        self._attrs_out[key] = clean_val
        try:
            self._span.set_attribute(key, clean_val)
        except Exception:
            pass

    def set_input(self, value: Any) -> None:
        self.set_attribute("langfuse.observation.input", _truncate_value(value))

    def set_output(self, value: Any) -> None:
        self.set_attribute("langfuse.observation.output", _truncate_value(value))

    def __getattr__(self, item: str) -> Any:
        return getattr(self._span, item)


def _to_otlp_attributes(attrs: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Convert flat attributes dict to OTLP JSON KeyValue list."""
    out = []
    for k, v in attrs.items():
        if isinstance(v, bool):
            out.append({"key": k, "value": {"boolValue": v}})
        elif isinstance(v, int):
            out.append({"key": k, "value": {"intValue": str(v)}})
        elif isinstance(v, float):
            out.append({"key": k, "value": {"doubleValue": v}})
        elif isinstance(v, list):
            out.append(
                {
                    "key": k,
                    "value": {
                        "arrayValue": {
                            "values": [{"stringValue": str(item)} for item in v]
                        }
                    },
                }
            )
        else:
            out.append({"key": k, "value": {"stringValue": str(v)}})
    return out


class _AsyncBatchSender:
    """Bounded background batch sender so observability never blocks the RAG hot path."""

    def __init__(self, service_name: str, max_queue: int = 512):
        self.service_name = service_name
        self._queue: "queue.Queue[Dict[str, Any]]" = queue.Queue(maxsize=max_queue)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="rag-otel-batch", daemon=True)
        self._started = False
        self._lock = threading.Lock()
        self.dropped_spans = 0

    def _ensure_started(self) -> None:
        if self._started:
            return
        with self._lock:
            if not self._started:
                self._started = True
                self._thread.start()
                atexit.register(self.flush, 2.0)

    def enqueue(self, record: Dict[str, Any]) -> None:
        self._ensure_started()
        try:
            self._queue.put_nowait(record)
        except queue.Full:
            self.dropped_spans += 1

    def _run(self) -> None:
        while not self._stop.is_set():
            batch: List[Dict[str, Any]] = []
            try:
                first = self._queue.get(timeout=0.5)
                batch.append(first)
            except queue.Empty:
                continue
            while len(batch) < 32:
                try:
                    batch.append(self._queue.get_nowait())
                except queue.Empty:
                    break
            self._post_batch(batch)

    def flush(self, timeout: float = 2.0) -> None:
        batch: List[Dict[str, Any]] = []
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                batch.append(self._queue.get_nowait())
            except queue.Empty:
                break
        if batch:
            self._post_batch(batch)

    def _post_batch(self, records: List[Dict[str, Any]]) -> None:
        pub = os.getenv("LANGFUSE_PUBLIC_KEY")
        sec = os.getenv("LANGFUSE_SECRET_KEY")
        if not (pub and sec and records):
            return
        host = (
            os.getenv("LANGFUSE_HOST")
            or os.getenv("LANGFUSE_BASE_URL")
            or "http://localhost:3000"
        ).rstrip("/")
        endpoint = f"{host}/api/public/otel/v1/traces"
        auth = base64.b64encode(f"{pub}:{sec}".encode("utf-8")).decode("ascii")
        ingestion_version = os.getenv("LANGFUSE_INGESTION_VERSION", "4")

        otlp_spans = []
        for record in records:
            span_obj: Dict[str, Any] = {
                "traceId": record["trace_id"],
                "spanId": record["span_id"],
                "name": record["name"],
                "kind": 1,
                "startTimeUnixNano": str(record.get("start_time_ns", time.time_ns())),
                "endTimeUnixNano": str(record.get("end_time_ns", time.time_ns())),
                "attributes": _to_otlp_attributes(record["attributes"]),
            }
            if record.get("parent_span_id"):
                span_obj["parentSpanId"] = record["parent_span_id"]
            otlp_spans.append(span_obj)

        payload = {
            "resourceSpans": [
                {
                    "resource": {
                        "attributes": _to_otlp_attributes({"service.name": self.service_name})
                    },
                    "scopeSpans": [
                        {
                            "scope": {"name": self.service_name},
                            "spans": otlp_spans,
                        }
                    ],
                }
            ]
        }
        try:
            req = urllib.request.Request(
                endpoint,
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Basic {auth}",
                    "x-langfuse-ingestion-version": ingestion_version,
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=3.0):
                pass
        except Exception as exc:
            logger.debug(f"Langfuse batch export skipped ({len(records)} spans): {exc}")


_SHARED_BATCH_SENDER = _AsyncBatchSender("rag-chatbot")


class RAGTracer:
    """OTel-first pluggable tracer emitting unified parent-child trees for Langfuse v3 & LangSmith."""

    def __init__(
        self,
        providers: Any = None,
        service_name: str = "rag-chatbot",
        max_recorded_spans: int = 200,
    ):
        self.providers = normalize_providers(providers)
        self.service_name = service_name
        self.tracer = trace.get_tracer(service_name)
        self.recorded_spans: deque[Dict[str, Any]] = deque(maxlen=max_recorded_spans)

    @classmethod
    def from_config(cls, config: Any) -> "RAGTracer":
        providers = None
        if config is not None and hasattr(config, "get_query_config"):
            try:
                providers = config.get_query_config("observability.providers", None)
            except Exception:
                providers = None
        return cls(providers=providers)

    @contextmanager
    def trace_span(self, name: str, attributes: Optional[Dict[str, Any]] = None):
        """Record a nested OTel/Langfuse GenAI span sharing traceId & parentSpanId across the request."""
        sanitized = _sanitize_attributes(attributes)
        parent_trace_id = _ACTIVE_TRACE_ID.get()
        parent_span_id = _ACTIVE_SPAN_ID.get()
        parent_meta = _ACTIVE_TRACE_META.get()

        request_id = sanitized.get("request_id") or (parent_meta or {}).get("request_id")
        is_root = parent_trace_id is None
        trace_id = parent_trace_id or trace_id_for_request(request_id)
        span_id = uuid.uuid4().hex[:16]

        # Propagate Langfuse v3 trace metadata (user, session, tags, trace name)
        trace_meta = dict(parent_meta or {})
        if sanitized.get("user_id") and not trace_meta.get("user_id"):
            trace_meta["user_id"] = str(sanitized["user_id"])
        if sanitized.get("session_id") and not trace_meta.get("session_id"):
            trace_meta["session_id"] = str(sanitized["session_id"])
        if request_id and not trace_meta.get("request_id"):
            trace_meta["request_id"] = str(request_id)
        if is_root:
            trace_meta["trace_name"] = name

        sanitized.setdefault("langfuse.observation.type", _infer_observation_type(name))
        if trace_meta.get("user_id"):
            sanitized.setdefault("langfuse.user.id", trace_meta["user_id"])
        if trace_meta.get("session_id"):
            sanitized.setdefault("langfuse.session.id", trace_meta["session_id"])
        if trace_meta.get("request_id"):
            sanitized.setdefault("langfuse.trace.metadata.request_id", trace_meta["request_id"])
        if is_root:
            sanitized.setdefault("langfuse.trace.name", name)

        tok_trace = _ACTIVE_TRACE_ID.set(trace_id)
        tok_span = _ACTIVE_SPAN_ID.set(span_id)
        tok_meta = _ACTIVE_TRACE_META.set(trace_meta)

        start_ns = time.time_ns()
        start = time.perf_counter()
        with self.tracer.start_as_current_span(name) as span:
            proxy = _SpanProxy(span, sanitized)
            for k, v in list(sanitized.items()):
                proxy.set_attribute(k, v)
            try:
                yield proxy
            except Exception as exc:
                proxy.set_attribute("langfuse.observation.level", "ERROR")
                proxy.set_attribute("error.type", type(exc).__name__)
                proxy.set_attribute("error.message", str(exc)[:500])
                raise
            finally:
                end_ns = time.time_ns()
                latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
                proxy.set_attribute("rag.latency_ms", latency_ms)
                record = {
                    "name": name,
                    "trace_id": trace_id,
                    "span_id": span_id,
                    "parent_span_id": parent_span_id,
                    "start_time_ns": start_ns,
                    "end_time_ns": end_ns,
                    "attributes": dict(sanitized),
                    "providers": list(self.providers),
                }
                self.recorded_spans.append(record)
                self._export_non_blocking(record)
                _ACTIVE_TRACE_ID.reset(tok_trace)
                _ACTIVE_SPAN_ID.reset(tok_span)
                _ACTIVE_TRACE_META.reset(tok_meta)

    def _export_non_blocking(self, record: Dict[str, Any]) -> None:
        """Forward span metadata to configured providers; never raise on exporter failure."""
        for provider in self.providers:
            try:
                if provider == "langsmith":
                    self._export_langsmith(record)
                elif provider == "langfuse":
                    self._export_langfuse(record)
            except Exception as exc:
                logger.debug(f"Observability export skipped for {provider}: {exc}")

    def _export_langsmith(self, record: Dict[str, Any]) -> None:
        api_key = os.getenv("LANGSMITH_API_KEY")
        if not api_key:
            return
        from langsmith import Client

        client = Client(api_key=api_key)
        run_type = "retriever" if record["name"] in ("retrieve", "rerank") else "chain"
        client.create_run(
            name=f"{self.service_name}.{record['name']}",
            run_type=run_type,
            inputs={"attributes": record["attributes"]},
            outputs={"rag.latency_ms": record["attributes"].get("rag.latency_ms")},
            extra={"metadata": record["attributes"]},
            project_name=os.getenv("LANGSMITH_PROJECT", self.service_name),
        )

    def _export_langfuse(self, record: Dict[str, Any]) -> None:
        """Export span to Langfuse v3 OTLP endpoint (batch async or direct when monkeypatched in tests)."""
        pub = os.getenv("LANGFUSE_PUBLIC_KEY")
        sec = os.getenv("LANGFUSE_SECRET_KEY")
        if not (pub and sec):
            return
        # Default to non-blocking background batch queue so Langfuse latency never stalls user chat;
        # set LANGFUSE_SYNC_EXPORT=1 only in unit tests that assert the HTTP payload immediately.
        if os.getenv("LANGFUSE_SYNC_EXPORT", "").lower() in ("1", "true", "yes"):
            _SHARED_BATCH_SENDER._post_batch([record])
            return
        _SHARED_BATCH_SENDER.enqueue(record)

    @staticmethod
    def flush(timeout: float = 2.0) -> None:
        _SHARED_BATCH_SENDER.flush(timeout=timeout)

    def export_score(
        self,
        trace_id: str,
        name: str,
        value: float,
        comment: Optional[str] = None,
    ) -> bool:
        """Send a non-blocking evaluation/feedback score to Langfuse v3 (/api/public/scores)."""
        if "langfuse" not in self.providers:
            return False
        pub = os.getenv("LANGFUSE_PUBLIC_KEY")
        sec = os.getenv("LANGFUSE_SECRET_KEY")
        if not (pub and sec and trace_id):
            return False
        resolved_trace_id = (
            trace_id
            if (len(trace_id) == 32 and all(c in "0123456789abcdef" for c in trace_id.lower()))
            else trace_id_for_request(trace_id)
        )
        host = (
            os.getenv("LANGFUSE_HOST")
            or os.getenv("LANGFUSE_BASE_URL")
            or "http://localhost:3000"
        ).rstrip("/")
        endpoint = f"{host}/api/public/scores"
        auth = base64.b64encode(f"{pub}:{sec}".encode("utf-8")).decode("ascii")
        payload: Dict[str, Any] = {
            "traceId": resolved_trace_id,
            "name": name,
            "value": float(value),
        }
        if comment:
            payload["comment"] = str(comment)[:500]
        try:
            req = urllib.request.Request(
                endpoint,
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Basic {auth}",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=2.0):
                return True
        except Exception as exc:
            logger.debug(f"Langfuse score export skipped: {exc}")
            return False

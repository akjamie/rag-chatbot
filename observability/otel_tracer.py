import base64
import json
import os
import time
import urllib.request
import uuid
from contextlib import contextmanager
from typing import Any, Dict, List, Optional

from opentelemetry import trace

from utils.logging_util import logger

_SENSITIVE_KEYS = {"password", "token", "secret", "api_key", "authorization", "cookie"}


def _sanitize_attributes(attrs: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Strip sensitive/PII keys and coerce values to OTel-safe primitives."""
    if not attrs:
        return {}
    clean: Dict[str, Any] = {}
    for k, v in attrs.items():
        if any(s in str(k).lower() for s in _SENSITIVE_KEYS):
            continue
        if isinstance(v, (str, bool, int, float)):
            clean[k] = v
        elif isinstance(v, (list, tuple)):
            clean[k] = [str(item) for item in v[:20]]
        elif v is not None:
            clean[k] = str(v)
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
    """Forwards set_attribute calls to both the OTel span and the exported record."""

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


class RAGTracer:
    """OTel-first pluggable tracer supporting Langfuse and LangSmith via config."""

    def __init__(self, providers: Any = None, service_name: str = "rag-chatbot"):
        self.providers = normalize_providers(providers)
        self.service_name = service_name
        self.tracer = trace.get_tracer(service_name)
        self.recorded_spans: List[Dict[str, Any]] = []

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
        """Record an OTel GenAI span and forward to active exporters without failing queries."""
        sanitized = _sanitize_attributes(attributes)
        start_ns = time.time_ns()
        start = time.perf_counter()
        with self.tracer.start_as_current_span(name) as span:
            proxy = _SpanProxy(span, sanitized)
            for k, v in list(sanitized.items()):
                proxy.set_attribute(k, v)
            try:
                yield proxy
            finally:
                end_ns = time.time_ns()
                latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
                proxy.set_attribute("rag.latency_ms", latency_ms)
                record = {
                    "name": name,
                    "start_time_ns": start_ns,
                    "end_time_ns": end_ns,
                    "attributes": dict(sanitized),
                    "providers": list(self.providers),
                }
                self.recorded_spans.append(record)
                self._export_non_blocking(record)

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
        pub = os.getenv("LANGFUSE_PUBLIC_KEY")
        sec = os.getenv("LANGFUSE_SECRET_KEY")
        if not (pub and sec):
            return
        host = (
            os.getenv("LANGFUSE_HOST")
            or os.getenv("LANGFUSE_BASE_URL")
            or "https://cloud.langfuse.com"
        ).rstrip("/")
        endpoint = f"{host}/api/public/otel/v1/traces"
        auth = base64.b64encode(f"{pub}:{sec}".encode("utf-8")).decode("ascii")
        payload = {
            "resourceSpans": [
                {
                    "resource": {
                        "attributes": _to_otlp_attributes(
                            {"service.name": self.service_name}
                        )
                    },
                    "scopeSpans": [
                        {
                            "scope": {"name": self.service_name},
                            "spans": [
                                {
                                    "traceId": uuid.uuid4().hex,
                                    "spanId": uuid.uuid4().hex[:16],
                                    "name": record["name"],
                                    "kind": 1,
                                    "startTimeUnixNano": str(
                                        record.get("start_time_ns", time.time_ns())
                                    ),
                                    "endTimeUnixNano": str(
                                        record.get("end_time_ns", time.time_ns())
                                    ),
                                    "attributes": _to_otlp_attributes(
                                        record["attributes"]
                                    ),
                                }
                            ],
                        }
                    ],
                }
            ]
        }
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
            pass

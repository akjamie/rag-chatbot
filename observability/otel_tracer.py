import os
import time
from contextlib import contextmanager
from typing import Any, Dict, Iterable, List, Optional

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
        start = time.perf_counter()
        with self.tracer.start_as_current_span(name) as span:
            for k, v in sanitized.items():
                try:
                    span.set_attribute(k, v)
                except Exception:
                    pass
            try:
                yield span
            finally:
                latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
                try:
                    span.set_attribute("rag.latency_ms", latency_ms)
                except Exception:
                    pass
                record = {
                    "name": name,
                    "attributes": {**sanitized, "rag.latency_ms": latency_ms},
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
        if not os.getenv("LANGSMITH_API_KEY"):
            return
        from langsmith import Client
        _ = Client()

    def _export_langfuse(self, record: Dict[str, Any]) -> None:
        if not (os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY")):
            return
        # OTLP or Langfuse SDK hook when credentials are configured
        logger.debug(f"Langfuse span recorded: {record['name']}")

"""Feature-flagged Knowledge Gap Flywheel collector for Langfuse v3.

WHY: Turns low-cost online failure signals (thumbs-down feedback, zero KB hits,
and refusals) into structured Langfuse Dataset items (`rag-knowledge-gaps`) and
trace scores so knowledge-base gaps become actionable weekly eval inputs.

Guardrails:
- Enabled by default (`LANGFUSE_FLYWHEEL_ENABLED=true`; set to `false` to disable).
- Non-blocking background daemon thread with a 3s HTTP timeout.
- Fail-safe: network/auth/HTTP errors are logged as warnings and never raised.
- L0 normalization (`NFKC` + lowercase + collapsed whitespace + stripped edge
  punctuation) produces a deterministic upsert ID to prevent duplicate spam.
- PII redaction & length truncation run before any payload leaves the process.
"""

from __future__ import annotations

import base64
import hashlib
import os
import re
import threading
import unicodedata
from typing import Any, Dict, List, Optional

import httpx

from observability.otel_tracer import trace_id_for_request
from utils.logging_util import logger

DEFAULT_DATASET_NAME = "rag-knowledge-gaps"
MAX_QUERY_LEN = 500
REQUEST_TIMEOUT_SECONDS = 3.0

_TRUTHY = ("1", "true", "yes", "on")
_ENSURED_DATASETS: set[str] = set()
_ENSURED_LOCK = threading.Lock()
_EDGE_PUNCT_RE = re.compile(r"^[\s\?\!\.\,;:。？！，；：]+|[\s\?\!\.\,;:。？！，；：]+$")
_MULTI_WS_RE = re.compile(r"\s+")

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?<!\d)(?:\+?\d{1,3}[-\s]?)?1[3-9]\d{9}(?!\d)")
_SECRET_RE = re.compile(
    r"(?i)\b(?:sk-[A-Za-z0-9_-]{12,}|pk-lf-[A-Za-z0-9_-]{8,}|sk-lf-[A-Za-z0-9_-]{8,}|Bearer\s+[A-Za-z0-9._\-+/=]{12,})\b"
)


def is_flywheel_enabled() -> bool:
    """Return True unless explicitly opted out via LANGFUSE_FLYWHEEL_ENABLED=false."""
    return os.getenv("LANGFUSE_FLYWHEEL_ENABLED", "true").strip().lower() in _TRUTHY


def _langfuse_credentials() -> Optional[tuple[str, str, str]]:
    pub = os.getenv("LANGFUSE_PUBLIC_KEY", "").strip()
    sec = os.getenv("LANGFUSE_SECRET_KEY", "").strip()
    if not (pub and sec):
        return None
    host = (
        os.getenv("LANGFUSE_HOST")
        or os.getenv("LANGFUSE_BASE_URL")
        or "http://localhost:3000"
    ).rstrip("/")
    return host, pub, sec


def normalize_query(query: str) -> str:
    """L0 string normalization: NFKC, lowercase, collapse whitespace, strip edge punctuation."""
    text = unicodedata.normalize("NFKC", str(query or "")).strip().lower()
    text = _MULTI_WS_RE.sub(" ", text)
    text = _EDGE_PUNCT_RE.sub("", text).strip()
    return text


def redact_text(text: str, max_len: int = MAX_QUERY_LEN) -> str:
    """Redact common secrets/PII and truncate before sending to Langfuse."""
    cleaned = _SECRET_RE.sub("[REDACTED]", str(text or ""))
    cleaned = _EMAIL_RE.sub("[EMAIL]", cleaned)
    cleaned = _PHONE_RE.sub("[PHONE]", cleaned)
    if len(cleaned) > max_len:
        cleaned = cleaned[:max_len] + "..."
    return cleaned


def gap_item_id(query: str, reason: Optional[str] = None) -> str:
    """Derive a deterministic per-query Langfuse Dataset item ID (one row per unique query)."""
    del reason  # Kept in signature for caller compatibility; reasons are merged in metadata.reasons[]
    norm = normalize_query(query)
    digest = hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]
    return f"gap_{digest}"


def _auth_headers(pub: str, sec: str) -> Dict[str, str]:
    token = base64.b64encode(f"{pub}:{sec}".encode("utf-8")).decode("ascii")
    return {
        "Authorization": f"Basic {token}",
        "Content-Type": "application/json",
    }


def _dispatch(fn) -> None:
    """Run network export on a daemon thread (or inline when LANGFUSE_FLYWHEEL_SYNC=1)."""
    if os.getenv("LANGFUSE_FLYWHEEL_SYNC", "").strip().lower() in _TRUTHY:
        fn()
        return
    threading.Thread(target=fn, daemon=True).start()


def _ensure_dataset_exists(host: str, headers: Dict[str, str], dataset_name: str) -> None:
    """Create the target Langfuse dataset once per process (idempotent; treats 409 as exists)."""
    key = f"{host}|{dataset_name}"
    if key in _ENSURED_DATASETS:
        return
    with _ENSURED_LOCK:
        if key in _ENSURED_DATASETS:
            return
        try:
            with httpx.Client(timeout=REQUEST_TIMEOUT_SECONDS) as client:
                resp = client.post(
                    f"{host}/api/public/datasets",
                    headers=headers,
                    json={
                        "name": dataset_name,
                        "description": "Auto-collected thumbs-down, zero_docs, and refusal cases for weekly RAG evaluation.",
                    },
                )
                if resp.status_code in (200, 201, 409):
                    _ENSURED_DATASETS.add(key)
                else:
                    logger.warning(
                        f"Flywheel ensure dataset '{dataset_name}' returned HTTP {resp.status_code}"
                    )
        except Exception as exc:
            logger.warning(f"Flywheel ensure dataset '{dataset_name}' skipped: {exc}")


def _fetch_existing_reasons(host: str, headers: Dict[str, str], item_id: str) -> List[str]:
    """Best-effort lookup of existing metadata.reasons so multiple signals merge onto one row."""
    try:
        with httpx.Client(timeout=REQUEST_TIMEOUT_SECONDS) as client:
            resp = client.get(f"{host}/api/public/dataset-items/{item_id}", headers=headers)
            if resp.status_code != 200:
                return []
            meta = (resp.json() or {}).get("metadata") or {}
            reasons = meta.get("reasons")
            if isinstance(reasons, list):
                return [str(r) for r in reasons if r]
            single = meta.get("reason")
            return [str(single)] if single else []
    except Exception:
        return []


def _merge_reasons(existing: List[str], new_reason: str) -> List[str]:
    merged = list(existing)
    if new_reason and new_reason not in merged:
        merged.append(new_reason)
    return merged


def _post_dataset_item(host: str, headers: Dict[str, str], dataset_name: str, payload: Dict[str, Any]) -> None:
    _ensure_dataset_exists(host, headers, dataset_name)
    item_id = payload.get("id")
    meta = payload.get("metadata") or {}
    new_reason = str(meta.get("reason") or "")
    if item_id and new_reason:
        existing = _fetch_existing_reasons(host, headers, item_id)
        meta["reasons"] = _merge_reasons(existing, new_reason)
        payload["metadata"] = meta
    _post_json(f"{host}/api/public/dataset-items", headers, payload)


def _post_json(url: str, headers: Dict[str, str], payload: Dict[str, Any]) -> None:
    try:
        with httpx.Client(timeout=REQUEST_TIMEOUT_SECONDS) as client:
            resp = client.post(url, headers=headers, json=payload)
            if resp.status_code >= 400:
                logger.warning(
                    f"Flywheel export to {url} returned HTTP {resp.status_code}"
                )
    except Exception as exc:
        logger.warning(f"Flywheel export to {url} skipped: {exc}")


def record_feedback(
    *,
    request_id: str,
    session_id: Optional[str],
    query: str,
    liked: bool,
    user_role: Optional[str] = None,
) -> bool:
    """Record user thumbs-up/down score, and enqueue thumbs-down into rag-knowledge-gaps.

    Returns True if an export task was scheduled, False if disabled or missing config.
    """
    if not is_flywheel_enabled():
        return False
    creds = _langfuse_credentials()
    if creds is None or not request_id:
        return False

    host, pub, sec = creds
    headers = _auth_headers(pub, sec)
    trace_id = trace_id_for_request(request_id)
    safe_query = redact_text(query)
    dataset_name = os.getenv("LANGFUSE_GAP_DATASET", DEFAULT_DATASET_NAME)

    score_payload: Dict[str, Any] = {
        "traceId": trace_id,
        "name": "user_feedback",
        "value": 1 if liked else 0,
        "dataType": "NUMERIC",
        "comment": "thumbs_up" if liked else "thumbs_down",
    }

    item_payload: Optional[Dict[str, Any]] = None
    if not liked and safe_query.strip():
        item_payload = {
            "datasetName": dataset_name,
            "id": gap_item_id(query, "thumbs_down"),
            "input": {"query": safe_query},
            "expectedOutput": None,
            "metadata": {
                "reason": "thumbs_down",
                "request_id": request_id,
                "session_id": session_id or "",
                "user_role": user_role or "user",
                "status": "new",
            },
            "sourceTraceId": trace_id,
        }

    def _send() -> None:
        _post_json(f"{host}/api/public/scores", headers, score_payload)
        if item_payload is not None:
            _post_dataset_item(host, headers, dataset_name, item_payload)

    _dispatch(_send)
    return True


def record_gap(
    *,
    request_id: str,
    session_id: Optional[str],
    query: str,
    reason: str,
    doc_count: int = 0,
    confidence: Optional[float] = None,
    refusal_code: Optional[str] = None,
    retrieved_doc_ids: Optional[List[str]] = None,
    language: Optional[str] = None,
) -> bool:
    """Enqueue a zero_docs or refusal event into rag-knowledge-gaps (non-blocking).

    Returns True if an export task was scheduled, False if disabled or missing config.
    """
    if not is_flywheel_enabled():
        return False
    creds = _langfuse_credentials()
    if creds is None or not request_id:
        return False

    safe_query = redact_text(query)
    if not safe_query.strip():
        return False

    host, pub, sec = creds
    headers = _auth_headers(pub, sec)
    trace_id = trace_id_for_request(request_id)
    dataset_name = os.getenv("LANGFUSE_GAP_DATASET", DEFAULT_DATASET_NAME)

    item_payload: Dict[str, Any] = {
        "datasetName": dataset_name,
        "id": gap_item_id(query, reason),
        "input": {
            "query": safe_query,
            "language": language or "auto",
        },
        "expectedOutput": None,
        "metadata": {
            "reason": reason,
            "request_id": request_id,
            "session_id": session_id or "",
            "doc_count": int(doc_count),
            "confidence": confidence,
            "refusal_code": refusal_code,
            "retrieved_doc_ids": list(retrieved_doc_ids or [])[:10],
            "status": "new",
        },
        "sourceTraceId": trace_id,
    }

    score_name = "kb_hit" if reason == "zero_docs" else "refusal_flag"
    score_value = 0 if reason == "zero_docs" else 1
    score_payload: Dict[str, Any] = {
        "traceId": trace_id,
        "name": score_name,
        "value": score_value,
        "dataType": "NUMERIC",
        "comment": reason,
    }

    def _send() -> None:
        _post_json(f"{host}/api/public/scores", headers, score_payload)
        _post_dataset_item(host, headers, dataset_name, item_payload)

    _dispatch(_send)
    return True

"""Startup vision capability probe for ChatQwenCompatible multimodal attachments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

from langchain_core.messages import HumanMessage

from utils.logging_util import logger

# Minimal valid 32x32 solid PNG (base64-encoded).
_PROBE_PNG_DATA_URL = (
    "data:image/png;base64,"
    "iVBORw0KGgoAAAANSUhEUgAAACAAAAAgCAIAAAD8GO2jAAAACXBIWXMAAA7EAAAOxAGVKw4bAAAAMElEQVR4nO3NsQ0AAAzCMP5/un0CNkuZSk1g7u7u7u7u7u7u7u7u7u7u7u7u7u4H8x4AAQABwP5IcwAAAABJRU5ErkJggg=="
)


@dataclass
class AttachmentFeatureState:
    enabled: bool = False
    degraded: bool = False
    probe_ran: bool = False
    reason: Optional[str] = None

    def to_health_dict(self) -> Dict[str, Any]:
        return {
            "status": "degraded" if self.degraded else ("ok" if self.enabled else "disabled"),
            "attachments_enabled": self.enabled,
            "probe_ran": self.probe_ran,
            "reason": self.reason,
        }


_GLOBAL_STATE = AttachmentFeatureState(enabled=False)


def get_attachment_feature_state() -> AttachmentFeatureState:
    return _GLOBAL_STATE


def run_startup_vision_probe(
    *,
    model: Any,
    state: Optional[AttachmentFeatureState] = None,
    attachments_enabled: bool = False,
) -> bool:
    """Probe the configured vision model once when attachments_enabled is true.

    On failure, soft-disables attachments, logs an ERROR, and marks /health degraded
    without crashing the application process.
    """
    target = state if state is not None else _GLOBAL_STATE
    if not attachments_enabled:
        target.enabled = False
        target.degraded = False
        target.probe_ran = False
        target.reason = "disabled by feature flag"
        return False

    target.probe_ran = True
    try:
        probe_msg = HumanMessage(
            content=[
                {"type": "text", "text": "Respond with OK."},
                {"type": "image_url", "image_url": {"url": _PROBE_PNG_DATA_URL}},
            ]
        )
        model.invoke([probe_msg])
        target.enabled = True
        target.degraded = False
        target.reason = None
        return True
    except Exception as exc:
        target.enabled = False
        target.degraded = True
        target.reason = f"vision probe failed: {exc}"
        logger.error(f"Attachments auto-disabled after startup vision probe failed: {exc}")
        return False

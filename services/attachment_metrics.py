"""Thread-safe observability metrics for multimodal session attachments."""

from __future__ import annotations

from collections import defaultdict
import threading
from typing import Dict, List


class _AttachmentMetrics:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.upload_rejected_total: Dict[str, int] = defaultdict(int)
        self.parse_duration_ms: List[int] = []
        self.vision_pages_per_turn: List[int] = []
        self.expired_hits_total: int = 0

    def record_upload_rejected(self, reason: str) -> None:
        with self._lock:
            self.upload_rejected_total[str(reason or "unknown")] += 1

    def record_parse_duration_ms(self, duration_ms: int) -> None:
        with self._lock:
            self.parse_duration_ms.append(int(max(0, duration_ms)))
            if len(self.parse_duration_ms) > 1000:
                del self.parse_duration_ms[:-1000]

    def record_vision_pages(self, pages: int) -> None:
        with self._lock:
            self.vision_pages_per_turn.append(int(max(0, pages)))
            if len(self.vision_pages_per_turn) > 1000:
                del self.vision_pages_per_turn[:-1000]

    def record_expired_hit(self) -> None:
        with self._lock:
            self.expired_hits_total += 1

    def snapshot(self) -> Dict[str, object]:
        with self._lock:
            return {
                "attachment_upload_rejected_total": dict(self.upload_rejected_total),
                "attachment_parse_duration_ms_count": len(self.parse_duration_ms),
                "attachment_parse_duration_ms_sum": sum(self.parse_duration_ms),
                "attachment_vision_pages_per_turn_count": len(self.vision_pages_per_turn),
                "attachment_vision_pages_per_turn_sum": sum(self.vision_pages_per_turn),
                "attachment_expired_hits_total": self.expired_hits_total,
            }


attachment_metrics = _AttachmentMetrics()

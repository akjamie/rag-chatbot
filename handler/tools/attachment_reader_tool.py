"""Built-in AttachmentReaderTool for TOC-first text/vision access to session attachments."""

from __future__ import annotations

import base64
import io
import time
import zipfile
from typing import Any, Dict, List, Optional

from api.auth import AuthUser
from handler.tools.base_tool import BaseTool, ToolArgument, ToolCategory, ToolDescription
from handler.trace import emit_trace, elapsed_ms
from services.attachment_acl import can_access_attachment
from services.attachment_metrics import attachment_metrics
from services.attachment_storage import sanitize_image_bytes
from services.retention_cleanup import is_attachment_expired

MAX_TEXT_CHARS = 24_000  # ~6k tokens budget
DEFAULT_MAX_VISION_IMAGES = 4


def wrap_attached_file(filename: str, content: str) -> str:
    """Wrap attachment content in a data-only boundary and escape closing tags."""
    safe_name = (filename or "attachment").replace('"', "'")
    escaped = (content or "").replace("</attached_file>", "&lt;/attached_file&gt;")
    return f'<attached_file name="{safe_name}">\n{escaped}\n</attached_file>'


def _parse_page_spec(pages: Optional[str], total_pages: int) -> List[int]:
    if not pages:
        return list(range(1, min(total_pages, DEFAULT_MAX_VISION_IMAGES) + 1))
    result: List[int] = []
    for part in str(pages).split(","):
        part = part.strip()
        if not part:
            continue
        try:
            if "-" in part:
                lo_s, hi_s = part.split("-", 1)
                lo, hi = max(1, int(lo_s)), min(total_pages, int(hi_s))
                if lo <= hi:
                    result.extend(range(lo, hi + 1))
            else:
                p = int(part)
                if 1 <= p <= total_pages:
                    result.append(p)
        except ValueError as exc:
            raise ValueError(f"Invalid page specification: '{part}'") from exc
    return result


def _trace_summary(
    *,
    attachment_id: str,
    filename: str,
    mime_type: str,
    mode: str,
    pages: Optional[str] = None,
    chars_returned: int = 0,
    image_count: int = 0,
    parse_ms: int = 0,
) -> Dict[str, Any]:
    """Explicit allowlist for trace/Langfuse frames (NEVER includes Base64 or raw content)."""
    return {
        "attachment_id": attachment_id,
        "filename": filename,
        "mime_type": mime_type,
        "mode": mode,
        "pages": pages,
        "chars_returned": chars_returned,
        "image_count": image_count,
        "parse_ms": parse_ms,
    }


def _extract_embedded_ooxml_images(data: bytes, prefix: str, limit: int) -> List[Dict[str, Any]]:
    images: List[Dict[str, Any]] = []
    with zipfile.ZipFile(io.BytesIO(data), "r") as zf:
        for name in sorted(zf.namelist()):
            if not name.startswith(prefix):
                continue
            low = name.lower()
            if low.endswith(".png"):
                mime = "image/png"
            elif low.endswith((".jpg", ".jpeg")):
                mime = "image/jpeg"
            elif low.endswith(".webp"):
                mime = "image/webp"
            else:
                continue
            raw = sanitize_image_bytes(zf.read(name), mime)
            b64 = base64.b64encode(raw).decode("ascii")
            images.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})
            if len(images) >= limit:
                break
    return images


class AttachmentReaderTool(BaseTool[Dict[str, Any]]):
    """Read chatbot session attachments on demand (TOC, text, PDF render, DOCX/PPTX images)."""

    def __init__(self, config: Any, repo: Any, storage: Any):
        super().__init__(config)
        self.repo = repo
        self.storage = storage

    def _validate_config(self) -> None:
        return None

    @property
    def description(self) -> ToolDescription:
        # SECURITY: user_id, tenant_id, conversation_id are intentionally EXCLUDED.
        return ToolDescription(
            name="attachment_reader",
            description="Read a chatbot session attachment (TOC, text slice, or vision images).",
            category=ToolCategory.RETRIEVAL,
            args={
                "attachment_id": ToolArgument(
                    description="Target attachment ID; omit to pick latest active attachment.",
                    type="str",
                    example="att_01J...",
                    optional=True,
                ),
                "mode": ToolArgument(
                    description="Read mode: 'text' or 'vision'.",
                    type="str",
                    example="text",
                    optional=True,
                ),
                "pages": ToolArgument(
                    description="Page range for PDF/PPTX, e.g. '3' or '1-3'.",
                    type="str",
                    example="3",
                    optional=True,
                ),
                "section": ToolArgument(
                    description="DOCX heading or para_range:0-40.",
                    type="str",
                    example="para_range:0-40",
                    optional=True,
                ),
                "sheet": ToolArgument(
                    description="XLSX sheet name.",
                    type="str",
                    example="Sheet1",
                    optional=True,
                ),
                "rows": ToolArgument(
                    description="Row slice for XLSX/CSV, e.g. '2-200'.",
                    type="str",
                    example="2-200",
                    optional=True,
                ),
                "query": ToolArgument(
                    description="Keyword filter across attachment units.",
                    type="str",
                    example="error",
                    optional=True,
                ),
            },
            return_type="dict",
        )

    def _max_vision_images(self) -> int:
        try:
            val = self.config.get("tools.attachment_reader.max_vision_images_per_turn", DEFAULT_MAX_VISION_IMAGES)
            return max(1, int(val))
        except Exception:
            return DEFAULT_MAX_VISION_IMAGES

    def run(
        self,
        attachment_id: Optional[str] = None,
        mode: Optional[str] = None,
        pages: Optional[str] = None,
        section: Optional[str] = None,
        sheet: Optional[str] = None,
        rows: Optional[str] = None,
        query: Optional[str] = None,
        user_context: Optional[Dict[str, Any]] = None,
        **_ignored_llm_kwargs: Any,
    ) -> Dict[str, Any]:
        """Execute attachment read strictly under server-supplied user_context."""
        start = time.perf_counter()
        ctx = user_context or {}
        user = AuthUser(
            user_id=str(ctx.get("user_id") or ""),
            role=str(ctx.get("role") or "member"),
            auth_mode="internal",
            tenant_id=ctx.get("tenant_id"),
        )
        conversation_id = str(ctx.get("conversation_id") or "")

        record = (
            self.repo.get_attachment(attachment_id)
            if attachment_id
            else self.repo.get_latest_active_attachment(conversation_id)
        )
        if not record:
            return {"error_code": "ATTACHMENT_NOT_FOUND", "error_message": "Attachment not found."}

        if not can_access_attachment(
            user=user,
            conversation_user_id=record.get("conversation_user_id"),
            attachment_user_id=record.get("user_id"),
            attachment_conversation_id=record.get("conversation_id"),
            requested_conversation_id=conversation_id,
            attachment_tenant_id=record.get("tenant_id"),
        ):
            return {"error_code": "ATTACHMENT_FORBIDDEN", "error_message": "Access denied."}

        if record.get("expires_at") is not None and is_attachment_expired(record["expires_at"]):
            attachment_metrics.record_expired_hit()
            return {"error_code": "ATTACHMENT_EXPIRED", "error_message": "Attachment has expired."}

        att_id = record["attachment_id"]
        filename = record["filename"]
        mime_type = record["mime_type"]

        # TOC-first when mode is omitted and only attachment_id was requested
        effective_mode = mode or ("toc" if not any([pages, section, sheet, rows, query]) else "text")
        if effective_mode == "toc":
            result = {
                "mode": "toc",
                "attachment_id": att_id,
                "filename": filename,
                "mime_type": mime_type,
                "page_count": record.get("page_count"),
                "unit_count": record.get("unit_count"),
                "has_images": bool(record.get("has_images")),
            }
            emit_trace(
                "attachment_reader",
                "end",
                tool="attachment_reader",
                output=_trace_summary(
                    attachment_id=att_id,
                    filename=filename,
                    mime_type=mime_type,
                    mode="toc",
                    parse_ms=elapsed_ms(start),
                ),
                duration_ms=elapsed_ms(start),
            )
            return result

        if effective_mode == "vision":
            limit = self._max_vision_images()
            raw_bytes = self.storage.get_bytes(record["storage_key"])
            images: List[Dict[str, Any]] = []
            if mime_type == "application/pdf":
                import fitz

                doc = fitz.open(stream=raw_bytes, filetype="pdf")
                try:
                    try:
                        page_nums = _parse_page_spec(pages, len(doc))[:limit]
                    except ValueError as exc:
                        return {"error_code": "INVALID_PAGE_SPEC", "error_message": str(exc)}
                    for pno in page_nums:
                        page = doc[pno - 1]
                        pix = page.get_pixmap(dpi=150)
                        png_bytes = sanitize_image_bytes(pix.tobytes("png"), "image/png")
                        b64 = base64.b64encode(png_bytes).decode("ascii")
                        images.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}})
                finally:
                    doc.close()
            elif mime_type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
                images = _extract_embedded_ooxml_images(raw_bytes, "word/media/", limit)
            elif mime_type == "application/vnd.openxmlformats-officedocument.presentationml.presentation":
                images = _extract_embedded_ooxml_images(raw_bytes, "ppt/media/", limit)
            elif mime_type.startswith("image/"):
                cleaned = sanitize_image_bytes(raw_bytes, mime_type)
                b64 = base64.b64encode(cleaned).decode("ascii")
                images = [{"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{b64}"}}]

            attachment_metrics.record_vision_pages(len(images))
            emit_trace(
                "attachment_reader",
                "end",
                tool="attachment_reader",
                output=_trace_summary(
                    attachment_id=att_id,
                    filename=filename,
                    mime_type=mime_type,
                    mode="vision",
                    pages=pages,
                    image_count=len(images),
                    parse_ms=elapsed_ms(start),
                ),
                duration_ms=elapsed_ms(start),
            )
            return {
                "mode": "vision",
                "attachment_id": att_id,
                "filename": filename,
                "image_count": len(images),
                "images": images,
            }

        # Text mode (<= ~6k tokens / 24k chars)
        text = record.get("extracted_text") or ""
        if query:
            matching = [line for line in text.splitlines() if query.lower() in line.lower()]
            text = "\n".join(matching)
        text = text[:MAX_TEXT_CHARS]
        wrapped = wrap_attached_file(filename, text)

        emit_trace(
            "attachment_reader",
            "end",
            tool="attachment_reader",
            output=_trace_summary(
                attachment_id=att_id,
                filename=filename,
                mime_type=mime_type,
                mode="text",
                pages=pages,
                chars_returned=len(text),
                parse_ms=elapsed_ms(start),
            ),
            duration_ms=elapsed_ms(start),
        )
        return {
            "mode": "text",
            "attachment_id": att_id,
            "filename": filename,
            "content": wrapped,
            "chars_returned": len(text),
        }

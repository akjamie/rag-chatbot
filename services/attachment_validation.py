"""Allowlist magic-number validation, size caps, and filename sanitization for attachments."""

from __future__ import annotations

from dataclasses import dataclass
import io
import os
import re
from typing import Iterable, Mapping, Optional
import zipfile

MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_TEXT_BYTES = 256 * 1024
MAX_DOC_BYTES = 20 * 1024 * 1024
MAX_TOTAL_BYTES = 25 * 1024 * 1024
MAX_IMAGES_PER_MESSAGE = 4
MAX_DOCS_PER_MESSAGE = 5
MAX_DOC_PAGES = 200

_IMAGE_EXT_MIME = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}

_TEXT_EXT_MIME = {
    ".txt": "text/plain",
    ".md": "text/markdown",
    ".log": "text/plain",
    ".json": "application/json",
    ".yaml": "application/yaml",
    ".yml": "application/yaml",
    ".xml": "application/xml",
    ".csv": "text/csv",
    ".py": "text/x-python",
    ".java": "text/x-java",
    ".js": "text/javascript",
    ".ts": "text/typescript",
    ".sql": "application/sql",
}

_OOXML_SPECS = {
    ".docx": (
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "word/document.xml",
    ),
    ".pptx": (
        "application/vnd.openxmlformats-officedocument.presentationml.presentation",
        "ppt/presentation.xml",
    ),
    ".xlsx": (
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        "xl/workbook.xml",
    ),
}

_CTRL_RE = re.compile(r"[\x00-\x1f\x7f]+")


class AttachmentValidationError(ValueError):
    def __init__(self, error_code: str, message: str, status_code: int = 415):
        super().__init__(message)
        self.error_code = error_code
        self.message = message
        self.status_code = status_code


@dataclass(frozen=True)
class ValidatedAttachment:
    filename: str
    mime_type: str
    category: str  # "image" | "text" | "document"
    size_bytes: int


def sanitize_filename(raw_name: Optional[str]) -> str:
    name = (raw_name or "attachment").replace("\\", "/")
    name = _CTRL_RE.sub("", name)
    name = name.rsplit("/", 1)[-1].strip()
    name = name.lstrip(".")
    return name[:180] or "attachment"


def _detect_image_mime(data: bytes) -> Optional[str]:
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def _is_valid_ooxml(data: bytes, required_entry: str) -> bool:
    if not data.startswith(b"PK\x03\x04"):
        return False
    try:
        with zipfile.ZipFile(io.BytesIO(data), "r") as zf:
            names = set(zf.namelist())
            return "[Content_Types].xml" in names and required_entry in names
    except zipfile.BadZipFile:
        return False


def validate_upload(filename: str, data: bytes, content_type: Optional[str] = None) -> ValidatedAttachment:
    clean_name = sanitize_filename(filename)
    ext = os.path.splitext(clean_name)[1].lower()
    size = len(data)

    if ext in _IMAGE_EXT_MIME:
        detected = _detect_image_mime(data)
        if detected is None:
            raise AttachmentValidationError("ATTACHMENT_UNSUPPORTED_TYPE", "Invalid image header bytes.", 415)
        if size > MAX_IMAGE_BYTES:
            raise AttachmentValidationError("ATTACHMENT_TOO_LARGE", "Image exceeds 10 MB limit.", 413)
        return ValidatedAttachment(clean_name, detected, "image", size)

    if ext in _TEXT_EXT_MIME:
        if b"\x00" in data:
            raise AttachmentValidationError("ATTACHMENT_UNSUPPORTED_TYPE", "Text file contains NUL bytes.", 415)
        try:
            data.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise AttachmentValidationError("ATTACHMENT_UNSUPPORTED_TYPE", f"Invalid UTF-8 text: {exc}", 415)
        if size > MAX_TEXT_BYTES:
            raise AttachmentValidationError("ATTACHMENT_TOO_LARGE", "Text attachment exceeds 256 KB limit.", 413)
        return ValidatedAttachment(clean_name, _TEXT_EXT_MIME[ext], "text", size)

    if ext == ".pdf":
        if not data.startswith(b"%PDF-"):
            raise AttachmentValidationError("ATTACHMENT_UNSUPPORTED_TYPE", "Invalid PDF header bytes.", 415)
        if size > MAX_DOC_BYTES:
            raise AttachmentValidationError("ATTACHMENT_TOO_LARGE", "PDF exceeds 20 MB limit.", 413)
        return ValidatedAttachment(clean_name, "application/pdf", "document", size)

    if ext in _OOXML_SPECS:
        mime, required_part = _OOXML_SPECS[ext]
        if not _is_valid_ooxml(data, required_part):
            raise AttachmentValidationError("ATTACHMENT_UNSUPPORTED_TYPE", f"Invalid {ext} OOXML archive.", 415)
        if size > MAX_DOC_BYTES:
            raise AttachmentValidationError("ATTACHMENT_TOO_LARGE", f"{ext} document exceeds 20 MB limit.", 413)
        return ValidatedAttachment(clean_name, mime, "document", size)

    raise AttachmentValidationError(
        "ATTACHMENT_UNSUPPORTED_TYPE",
        f"Unsupported attachment type: {ext or content_type or 'unknown'}",
        415,
    )


def validate_combined_limits(items: Iterable[Mapping[str, object]]) -> None:
    image_count = 0
    doc_count = 0
    total_bytes = 0
    for item in items:
        cat = str(item.get("category") or "")
        size = int(item.get("size_bytes") or 0)
        total_bytes += size
        if cat == "image":
            image_count += 1
        else:
            doc_count += 1
    if image_count > MAX_IMAGES_PER_MESSAGE:
        raise AttachmentValidationError("ATTACHMENT_TOO_LARGE", "Maximum 4 images per message.", 413)
    if doc_count > MAX_DOCS_PER_MESSAGE:
        raise AttachmentValidationError("ATTACHMENT_TOO_LARGE", "Maximum 5 documents per message.", 413)
    if total_bytes > MAX_TOTAL_BYTES:
        raise AttachmentValidationError("ATTACHMENT_TOO_LARGE", "Combined attachments exceed 25 MB limit.", 413)

"""Lightweight attachment parser producing metadata, unit counts, and extracted text."""

from __future__ import annotations

from dataclasses import dataclass
import io
import time
from typing import Optional

from services.attachment_metrics import attachment_metrics
from services.attachment_validation import AttachmentValidationError, MAX_DOC_PAGES
from utils.logging_util import logger


@dataclass(frozen=True)
class ParsedAttachment:
    page_count: Optional[int]
    unit_count: int
    has_images: bool
    extracted_text: str
    parse_ms: int


def parse_attachment_bytes(mime_type: str, data: bytes) -> ParsedAttachment:
    start = time.perf_counter()

    if mime_type.startswith("image/"):
        return ParsedAttachment(
            page_count=None,
            unit_count=1,
            has_images=True,
            extracted_text="",
            parse_ms=int((time.perf_counter() - start) * 1000),
        )

    if mime_type == "application/pdf":
        import fitz

        try:
            doc = fitz.open(stream=data, filetype="pdf")
        except Exception as exc:
            logger.warning(f"PDF parse failed: {exc}")
            raise AttachmentValidationError("PARSE_CORRUPT", "Failed to parse PDF document.", 422)
        try:
            if doc.is_encrypted:
                raise AttachmentValidationError("PARSE_ENCRYPTED", "Encrypted PDF is not supported.", 422)
            page_count = len(doc)
            if page_count > MAX_DOC_PAGES:
                raise AttachmentValidationError(
                    "ATTACHMENT_TOO_LARGE", f"PDF exceeds {MAX_DOC_PAGES} page hard cap.", 413
                )
            pages = []
            has_images = False
            for idx, page in enumerate(doc):
                pages.append(f"[Page {idx + 1}]\n{page.get_text('text')}")
                if not has_images and page.get_images(full=False):
                    has_images = True
            text = "\n\n".join(pages)
            return ParsedAttachment(
                page_count=page_count,
                unit_count=page_count,
                has_images=has_images,
                extracted_text=text,
                parse_ms=int((time.perf_counter() - start) * 1000),
            )
        finally:
            doc.close()

    if mime_type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
        import docx

        try:
            document = docx.Document(io.BytesIO(data))
            paragraphs = [p.text for p in document.paragraphs if p.text.strip()]
            headings = [p.text for p in document.paragraphs if p.style and "Heading" in (p.style.name or "")]
            has_images = any("image" in rel.reltype for rel in document.part.rels.values())
            return ParsedAttachment(
                page_count=None,
                unit_count=max(1, len(headings)),
                has_images=has_images,
                extracted_text="\n".join(paragraphs),
                parse_ms=int((time.perf_counter() - start) * 1000),
            )
        except Exception as exc:
            logger.warning(f"DOCX parse failed: {exc}")
            raise AttachmentValidationError("PARSE_CORRUPT", "Failed to parse DOCX document.", 422)

    if mime_type == "application/vnd.openxmlformats-officedocument.presentationml.presentation":
        from pptx import Presentation

        try:
            prs = Presentation(io.BytesIO(data))
            slide_texts = []
            has_images = False
            for idx, slide in enumerate(prs.slides, start=1):
                parts = []
                for shape in slide.shapes:
                    if getattr(shape, "has_text_frame", False):
                        parts.append(shape.text_frame.text)
                    if getattr(shape, "shape_type", None) == 13:  # PICTURE
                        has_images = True
                slide_texts.append(f"[Slide {idx}]\n" + "\n".join(parts))
            return ParsedAttachment(
                page_count=len(prs.slides),
                unit_count=len(prs.slides),
                has_images=has_images,
                extracted_text="\n\n".join(slide_texts),
                parse_ms=int((time.perf_counter() - start) * 1000),
            )
        except Exception as exc:
            logger.warning(f"PPTX parse failed: {exc}")
            raise AttachmentValidationError("PARSE_CORRUPT", "Failed to parse PPTX document.", 422)

    if mime_type == "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet":
        import openpyxl

        try:
            wb = openpyxl.load_workbook(io.BytesIO(data), read_only=True, data_only=True)
            sheets = list(wb.sheetnames)
            parts = []
            for name in sheets:
                ws = wb[name]
                rows = [
                    ",".join("" if cell is None else str(cell) for cell in row)
                    for row in list(ws.iter_rows(values_only=True))[:200]
                ]
                parts.append(f"[Sheet: {name}]\n" + "\n".join(rows))
            wb.close()
            return ParsedAttachment(
                page_count=None,
                unit_count=max(1, len(sheets)),
                has_images=False,
                extracted_text="\n\n".join(parts),
                parse_ms=int((time.perf_counter() - start) * 1000),
            )
        except Exception as exc:
            logger.warning(f"XLSX parse failed: {exc}")
            raise AttachmentValidationError("PARSE_CORRUPT", "Failed to parse XLSX spreadsheet.", 422)

    # Plain text / code / log / csv
    text = data.decode("utf-8")
    lines = text.splitlines()
    chunk_count = max(1, (len(lines) + 199) // 200)
    return ParsedAttachment(
        page_count=None,
        unit_count=chunk_count,
        has_images=False,
        extracted_text=text,
        parse_ms=int((time.perf_counter() - start) * 1000),
    )

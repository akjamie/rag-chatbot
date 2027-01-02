"""Unit tests for attachment magic-number, size, combined caps, and filename sanitization."""

import io
import zipfile

import pytest

from services.attachment_validation import (
    AttachmentValidationError,
    sanitize_filename,
    validate_combined_limits,
    validate_upload,
)


def _make_ooxml_bytes(required_entry: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("[Content_Types].xml", "<Types/>")
        zf.writestr(required_entry, "<doc/>")
    return buf.getvalue()


def test_spoofed_png_magic_bytes_rejected():
    with pytest.raises(AttachmentValidationError) as exc:
        validate_upload("fake.png", b"not actually a png file", content_type="image/png")
    assert exc.value.error_code == "ATTACHMENT_UNSUPPORTED_TYPE"
    assert exc.value.status_code == 415


def test_valid_png_and_pdf_and_csv_and_ooxml_accepted():
    png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32
    assert validate_upload("screen.png", png).mime_type == "image/png"
    assert validate_upload("report.pdf", b"%PDF-1.7\n%test").mime_type == "application/pdf"
    assert validate_upload("data.csv", b"col1,col2\n1,2\n").mime_type == "text/csv"
    assert validate_upload("notes.docx", _make_ooxml_bytes("word/document.xml")).mime_type.endswith("document")
    assert validate_upload("deck.pptx", _make_ooxml_bytes("ppt/presentation.xml")).mime_type.endswith("presentation")
    assert validate_upload("sheet.xlsx", _make_ooxml_bytes("xl/workbook.xml")).mime_type.endswith("sheet")


def test_text_with_nul_byte_rejected():
    with pytest.raises(AttachmentValidationError) as exc:
        validate_upload("bad.txt", b"hello\x00world")
    assert exc.value.error_code == "ATTACHMENT_UNSUPPORTED_TYPE"
    assert exc.value.status_code == 415


def test_oversized_image_and_text_rejected():
    png_big = b"\x89PNG\r\n\x1a\n" + b"\x00" * (10 * 1024 * 1024 + 1)
    with pytest.raises(AttachmentValidationError) as exc:
        validate_upload("big.png", png_big)
    assert exc.value.error_code == "ATTACHMENT_TOO_LARGE"
    assert exc.value.status_code == 413

    txt_big = b"a" * (256 * 1024 + 1)
    with pytest.raises(AttachmentValidationError) as exc:
        validate_upload("big.log", txt_big)
    assert exc.value.error_code == "ATTACHMENT_TOO_LARGE"
    assert exc.value.status_code == 413


def test_combined_per_message_limits_rejected():
    images = [{"category": "image", "size_bytes": 1024}] * 5
    with pytest.raises(AttachmentValidationError) as exc:
        validate_combined_limits(images)
    assert exc.value.error_code == "ATTACHMENT_TOO_LARGE"
    assert exc.value.status_code == 413

    docs = [{"category": "document", "size_bytes": 1024}] * 6
    with pytest.raises(AttachmentValidationError) as exc:
        validate_combined_limits(docs)
    assert exc.value.error_code == "ATTACHMENT_TOO_LARGE"

    huge_total = [{"category": "document", "size_bytes": 15 * 1024 * 1024}] * 2
    with pytest.raises(AttachmentValidationError) as exc:
        validate_combined_limits(huge_total)
    assert exc.value.error_code == "ATTACHMENT_TOO_LARGE"


def test_sanitize_filename_strips_traversal_and_controls():
    assert sanitize_filename("../../etc/passwd\r\n.txt") == "passwd.txt"
    assert sanitize_filename("..\\evil\\file\x00.pdf") == "file.pdf"

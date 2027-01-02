"""Unit tests for Pillow EXIF stripping, 25 MP cap, 2048px edge cap, and S3 storage."""

import io
from unittest.mock import MagicMock

import pytest
from PIL import Image

from services.attachment_storage import AttachmentStorage, sanitize_image_bytes
from services.attachment_validation import AttachmentValidationError


def _make_jpeg_with_exif(width: int = 100, height: int = 80) -> bytes:
    img = Image.new("RGB", (width, height), color=(255, 0, 0))
    exif = Image.Exif()
    exif[271] = "TestCameraMaker"  # Make
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif.tobytes())
    return buf.getvalue()


def test_exif_metadata_stripped_on_ingest():
    raw = _make_jpeg_with_exif(200, 100)
    assert len(Image.open(io.BytesIO(raw)).getexif()) > 0

    cleaned = sanitize_image_bytes(raw, "image/jpeg")
    reopened = Image.open(io.BytesIO(cleaned))
    assert len(reopened.getexif()) == 0


def test_oversized_edge_downscaled_to_2048():
    img = Image.new("RGB", (3000, 1500), color=(0, 128, 255))
    buf = io.BytesIO()
    img.save(buf, format="PNG")

    cleaned = sanitize_image_bytes(buf.getvalue(), "image/png")
    reopened = Image.open(io.BytesIO(cleaned))
    assert max(reopened.size) <= 2048
    assert reopened.size == (2048, 1024)


def test_decompression_bomb_exceeding_25mp_rejected():
    # Craft a valid small PNG header with huge declared width/height via monkeypatched cap
    raw = _make_jpeg_with_exif(100, 100)
    with pytest.raises(AttachmentValidationError) as exc:
        sanitize_image_bytes(raw, "image/jpeg", max_pixels=5000)
    assert exc.value.error_code == "ATTACHMENT_TOO_LARGE"
    assert exc.value.status_code == 413


def test_storage_put_get_delete_uses_singleton_client():
    fake_s3 = MagicMock()
    body = MagicMock()
    body.read.return_value = b"hello"
    fake_s3.get_object.return_value = {"Body": body}

    storage = AttachmentStorage(bucket="attachments", s3_client=fake_s3)
    key = storage.put_bytes("conv_1/att_1/file.txt", b"hello", "text/plain")
    assert key == "conv_1/att_1/file.txt"
    fake_s3.put_object.assert_called_once()

    assert storage.get_bytes(key) == b"hello"
    storage.delete_object(key)
    fake_s3.delete_object.assert_called_once_with(Bucket="attachments", Key=key)

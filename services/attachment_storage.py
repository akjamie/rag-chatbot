"""S3-compatible (MinIO) attachment storage with Pillow EXIF stripping & decompression-bomb guards."""

from __future__ import annotations

import io
import os
import threading
from typing import Any, Optional

from PIL import Image

from services.attachment_validation import AttachmentValidationError

MAX_IMAGE_PIXELS = 25_000_000
MAX_IMAGE_LONG_EDGE = 2048

_CLIENT_LOCK = threading.Lock()
_S3_CLIENT: Any = None


def sanitize_image_bytes(
    data: bytes,
    mime_type: str,
    *,
    max_pixels: int = MAX_IMAGE_PIXELS,
    max_long_edge: int = MAX_IMAGE_LONG_EDGE,
) -> bytes:
    """Decode with Pillow, guard against decompression bombs, strip EXIF, and cap long edge."""
    try:
        with Image.open(io.BytesIO(data)) as img:
            width, height = img.size
            if width * height > max_pixels:
                raise AttachmentValidationError(
                    "ATTACHMENT_TOO_LARGE",
                    f"Image pixel count {width * height} exceeds {max_pixels} limit.",
                    413,
                )
            working = img.convert("RGB") if mime_type == "image/jpeg" and img.mode not in ("RGB", "L") else img.copy()
    except AttachmentValidationError:
        raise
    except Exception as exc:
        raise AttachmentValidationError("PARSE_CORRUPT", f"Corrupt image payload: {exc}", 422)

    if max(working.size) > max_long_edge:
        scale = max_long_edge / float(max(working.size))
        new_size = (max(1, int(round(working.size[0] * scale))), max(1, int(round(working.size[1] * scale))))
        working = working.resize(new_size, Image.Resampling.LANCZOS)

    out = io.BytesIO()
    fmt = {"image/png": "PNG", "image/jpeg": "JPEG", "image/webp": "WEBP"}.get(mime_type, "PNG")
    # Saving without exif/info strips EXIF metadata cleanly.
    working.save(out, format=fmt)
    return out.getvalue()


def get_singleton_s3_client() -> Any:
    global _S3_CLIENT
    if _S3_CLIENT is not None:
        return _S3_CLIENT
    with _CLIENT_LOCK:
        if _S3_CLIENT is None:
            import boto3

            _S3_CLIENT = boto3.client(
                "s3",
                endpoint_url=os.getenv("S3_INTERNAL_ENDPOINT", "http://127.0.0.1:9000"),
                aws_access_key_id=os.getenv("S3_ACCESS_KEY", "minioadmin"),
                aws_secret_access_key=os.getenv("S3_SECRET_KEY", "minioadmin"),
                region_name=os.getenv("S3_REGION", "us-east-1"),
            )
    return _S3_CLIENT


class AttachmentStorage:
    """Thin S3/MinIO object storage wrapper using a reused singleton client."""

    def __init__(self, bucket: Optional[str] = None, s3_client: Any = None):
        self.bucket = bucket or os.getenv("S3_BUCKET", "rag-attachments")
        self._client = s3_client or get_singleton_s3_client()

    def put_bytes(self, storage_key: str, data: bytes, content_type: str) -> str:
        self._client.put_object(
            Bucket=self.bucket,
            Key=storage_key,
            Body=data,
            ContentType=content_type,
        )
        return storage_key

    def get_bytes(self, storage_key: str) -> bytes:
        resp = self._client.get_object(Bucket=self.bucket, Key=storage_key)
        return resp["Body"].read()

    def delete_object(self, storage_key: str) -> None:
        self._client.delete_object(Bucket=self.bucket, Key=storage_key)

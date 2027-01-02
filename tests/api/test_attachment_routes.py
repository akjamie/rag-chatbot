"""API tests for /v1/conversations/{conversation_id}/attachments routes."""

from datetime import datetime, timedelta, UTC
from unittest.mock import MagicMock

from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

import api.attachment_routes as att_routes
from api.auth import AuthUser, get_current_user
from conversation.v2_models import SessionAttachment, V2Base


def _build_test_app():
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    V2Base.metadata.create_all(bind=engine)
    SessionLocal = sessionmaker(bind=engine)

    objects = {}
    fake_storage = MagicMock()
    fake_storage.put_bytes.side_effect = lambda key, data, content_type: (objects.__setitem__(key, data) or key)
    fake_storage.get_bytes.side_effect = lambda key: objects[key]
    fake_storage.delete_object.side_effect = lambda key: objects.pop(key, None)

    app = FastAPI()
    app.include_router(att_routes.router)

    current_user = {"user": AuthUser(user_id="user_a", role="member", auth_mode="oidc", tenant_id=None)}
    app.dependency_overrides[get_current_user] = lambda: current_user["user"]
    app.dependency_overrides[att_routes.get_db_session_factory] = lambda: SessionLocal
    app.dependency_overrides[att_routes.get_attachment_storage] = lambda: fake_storage
    app.dependency_overrides[att_routes.get_quota_checker] = lambda: att_routes.InMemoryQuotaChecker()

    return TestClient(app), SessionLocal, objects, current_user


def test_upload_get_preview_delete_and_idempotency():
    client, _, objects, _ = _build_test_app()
    content = b"hello multimodal world"

    resp = client.post(
        "/v1/conversations/conv_new/attachments",
        files={"file": ("notes.txt", content, "text/plain")},
    )
    assert resp.status_code == 201
    data = resp.json()
    att_id = data["attachment_id"]
    assert data["status"] == "ready"
    assert data["unit_count"] == 1
    assert len(objects) == 1

    # Idempotent re-upload within same conversation
    dup = client.post(
        "/v1/conversations/conv_new/attachments",
        files={"file": ("notes.txt", content, "text/plain")},
    )
    assert dup.status_code == 201
    assert dup.json()["attachment_id"] == att_id
    assert len(objects) == 1

    # Metadata GET
    meta = client.get(f"/v1/conversations/conv_new/attachments/{att_id}")
    assert meta.status_code == 200
    assert meta.json()["filename"] == "notes.txt"

    # Preview streaming proxy
    prev = client.get(f"/v1/conversations/conv_new/attachments/{att_id}/preview")
    assert prev.status_code == 200
    assert prev.content == content
    assert "attachment;" in prev.headers.get("content-disposition", "")

    # Delete
    deleted = client.delete(f"/v1/conversations/conv_new/attachments/{att_id}")
    assert deleted.status_code == 200
    assert len(objects) == 0


def test_cross_user_forbidden_and_no_cross_user_dedup():
    client, _, objects, current_user = _build_test_app()
    content = b"shared content bytes"

    r1 = client.post("/v1/conversations/conv_a/attachments", files={"file": ("a.txt", content, "text/plain")})
    assert r1.status_code == 201
    att_a = r1.json()["attachment_id"]

    # Switch to user_b
    current_user["user"] = AuthUser(user_id="user_b", role="member", auth_mode="oidc", tenant_id=None)
    forbidden = client.get(f"/v1/conversations/conv_a/attachments/{att_a}/preview")
    assert forbidden.status_code == 403
    assert forbidden.json()["error_code"] == "ATTACHMENT_FORBIDDEN"

    # Upload identical bytes to user_b's own conversation -> must NOT dedup across users
    r2 = client.post("/v1/conversations/conv_b/attachments", files={"file": ("b.txt", content, "text/plain")})
    assert r2.status_code == 201
    assert r2.json()["attachment_id"] != att_a
    assert len(objects) == 2


def test_corrupt_pdf_returns_422_and_persists_failed_status():
    client, SessionLocal, _, _ = _build_test_app()
    bad_pdf = b"%PDF-1.7\nnot valid pdf body"
    resp = client.post("/v1/conversations/conv_pdf/attachments", files={"file": ("bad.pdf", bad_pdf, "application/pdf")})
    assert resp.status_code == 422
    body = resp.json()
    assert body["error_code"] == "PARSE_CORRUPT"
    assert body["status"] == "failed"

    with SessionLocal() as db:
        row = db.query(SessionAttachment).filter_by(attachment_id=body["attachment_id"]).one()
        assert row.status == "failed"
        assert row.error_code == "PARSE_CORRUPT"


def test_quota_exceeded_returns_429():
    client, _, _, _ = _build_test_app()
    # Reuse a single checker instance across requests
    checker = att_routes.InMemoryQuotaChecker(
        max_per_min=1, max_per_day=10, max_bytes_per_day=1024 * 1024, max_per_conversation=20
    )
    client.app.dependency_overrides[att_routes.get_quota_checker] = lambda: checker
    ok = client.post("/v1/conversations/conv_q/attachments", files={"file": ("1.txt", b"one", "text/plain")})
    assert ok.status_code == 201
    blocked = client.post("/v1/conversations/conv_q/attachments", files={"file": ("2.txt", b"two", "text/plain")})
    assert blocked.status_code == 429
    assert blocked.json()["error_code"] == "ATTACHMENT_QUOTA_EXCEEDED"


def test_expired_attachment_returns_410():
    client, SessionLocal, _, _ = _build_test_app()
    resp = client.post("/v1/conversations/conv_e/attachments", files={"file": ("e.txt", b"old", "text/plain")})
    att_id = resp.json()["attachment_id"]
    with SessionLocal() as db:
        row = db.query(SessionAttachment).filter_by(attachment_id=att_id).one()
        row.expires_at = datetime.now(UTC) - timedelta(minutes=1)
        db.commit()

    meta = client.get(f"/v1/conversations/conv_e/attachments/{att_id}")
    assert meta.status_code == 410
    assert meta.json()["error_code"] == "ATTACHMENT_EXPIRED"

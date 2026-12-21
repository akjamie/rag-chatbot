"""Security tests for OIDC least-privilege RBAC, fail-closed auth, and anti-spoofing."""

from types import SimpleNamespace
from unittest.mock import patch

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from api.auth import AuthUser, get_current_user, require_admin


def _generate_rsa_pair():
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    public_key = private_key.public_key()
    return private_key, public_key


def _make_test_app():
    app = FastAPI()

    @app.get("/auth/me")
    def me(user: AuthUser = Depends(get_current_user)):
        return {
            "user_id": user.user_id,
            "name": user.name or user.user_id,
            "email": user.email,
            "role": user.role,
            "auth_mode": user.auth_mode,
        }

    @app.post("/admin-only")
    def admin_only(user: AuthUser = Depends(require_admin)):
        return {"ok": True, "user_id": user.user_id}

    return app


def test_oidc_fail_closed_and_ignores_spoofed_headers(monkeypatch):
    private_key, public_key = _generate_rsa_pair()
    monkeypatch.setenv("AUTH_MODE", "oidc")
    monkeypatch.setenv("OIDC_ISSUER", "http://127.0.0.1:8080/realms/rag-portal")
    monkeypatch.setenv("OIDC_AUDIENCE", "rag-chatbot-ui,rag-kb-ui")
    monkeypatch.setenv("OIDC_JWKS_URL", "http://127.0.0.1:8080/realms/rag-portal/protocol/openid-connect/certs")
    monkeypatch.setenv("OIDC_ADMIN_GROUPS", "admin,rag-admins")

    client = TestClient(_make_test_app())

    # Missing token -> 401 even when spoofed headers are sent
    r_missing = client.get("/auth/me", headers={"X-User-Id": "boss", "X-User-Role": "admin"})
    assert r_missing.status_code == 401

    # Member token (no rag-admins group) with spoofed X-User-Id & X-User-Role
    member_token = jwt.encode(
        {
            "sub": "sub-member-123",
            "name": "Alice Member",
            "email": "alice@example.com",
            "iss": "http://127.0.0.1:8080/realms/rag-portal",
            "aud": "rag-kb-ui",
            "groups": [],
        },
        private_key,
        algorithm="RS256",
    )

    fake_jwk_client = SimpleNamespace(get_signing_key_from_jwt=lambda _tok: SimpleNamespace(key=public_key))
    with patch("api.auth._get_jwk_client", return_value=fake_jwk_client):
        r_me = client.get(
            "/auth/me",
            headers={
                "Authorization": f"Bearer {member_token}",
                "X-User-Id": "spoofed-victim",
                "X-User-Role": "admin",
            },
        )
        assert r_me.status_code == 200
        body = r_me.json()
        assert body["user_id"] == "sub-member-123"
        assert body["name"] == "Alice Member"
        assert body["role"] == "member"
        assert body["auth_mode"] == "oidc"

        # Least privilege: member denied on admin route even with spoofed header
        r_admin_denied = client.post(
            "/admin-only",
            headers={
                "Authorization": f"Bearer {member_token}",
                "X-User-Role": "admin",
            },
        )
        assert r_admin_denied.status_code == 403

        # Admin token (rag-admins group) allowed
        admin_token = jwt.encode(
            {
                "sub": "sub-admin-456",
                "name": "Bob Admin",
                "email": "bob@example.com",
                "iss": "http://127.0.0.1:8080/realms/rag-portal",
                "aud": "rag-chatbot-ui",
                "groups": ["rag-admins"],
            },
            private_key,
            algorithm="RS256",
        )
        r_admin_ok = client.post(
            "/admin-only",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert r_admin_ok.status_code == 200
        assert r_admin_ok.json() == {"ok": True, "user_id": "sub-admin-456"}

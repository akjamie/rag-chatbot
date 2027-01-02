"""Unit tests for attachment ACL enforcement (cross-user denial and NULL tenant_id)."""

from api.auth import AuthUser
from services.attachment_acl import can_access_attachment


def _make_user(user_id: str = "u1", tenant_id=None) -> AuthUser:
    return AuthUser(user_id=user_id, role="member", auth_mode="oidc", tenant_id=tenant_id)


def test_owner_with_null_tenant_id_allowed():
    user = _make_user(user_id="u1", tenant_id=None)
    assert (
        can_access_attachment(
            user=user,
            conversation_user_id="u1",
            attachment_user_id="u1",
            attachment_conversation_id="conv_1",
            requested_conversation_id="conv_1",
            attachment_tenant_id=None,
        )
        is True
    )


def test_cross_user_access_denied():
    user_b = _make_user(user_id="u2", tenant_id=None)
    assert (
        can_access_attachment(
            user=user_b,
            conversation_user_id="u1",
            attachment_user_id="u1",
            attachment_conversation_id="conv_1",
            requested_conversation_id="conv_1",
            attachment_tenant_id=None,
        )
        is False
    )


def test_mismatched_conversation_denied():
    user = _make_user(user_id="u1", tenant_id=None)
    assert (
        can_access_attachment(
            user=user,
            conversation_user_id="u1",
            attachment_user_id="u1",
            attachment_conversation_id="conv_1",
            requested_conversation_id="conv_2",
            attachment_tenant_id=None,
        )
        is False
    )


def test_non_null_tenant_mismatch_denied():
    user = _make_user(user_id="u1", tenant_id="tenant_a")
    assert (
        can_access_attachment(
            user=user,
            conversation_user_id="u1",
            attachment_user_id="u1",
            attachment_conversation_id="conv_1",
            requested_conversation_id="conv_1",
            attachment_tenant_id="tenant_b",
        )
        is False
    )


def test_non_null_tenant_match_allowed():
    user = _make_user(user_id="u1", tenant_id="tenant_a")
    assert (
        can_access_attachment(
            user=user,
            conversation_user_id="u1",
            attachment_user_id="u1",
            attachment_conversation_id="conv_1",
            requested_conversation_id="conv_1",
            attachment_tenant_id="tenant_a",
        )
        is True
    )

"""Hard ACL check for chatbot session attachments."""

from __future__ import annotations

from typing import Optional

from api.auth import AuthUser


def can_access_attachment(
    *,
    user: AuthUser,
    conversation_user_id: Optional[str],
    attachment_user_id: Optional[str],
    attachment_conversation_id: Optional[str],
    requested_conversation_id: Optional[str],
    attachment_tenant_id: Optional[str] = None,
) -> bool:
    """Enforce owner + conversation match, appending tenant_id only when non-null."""
    if not user or not user.user_id:
        return False
    if attachment_user_id != user.user_id:
        return False
    if conversation_user_id != user.user_id:
        return False
    if attachment_conversation_id != requested_conversation_id:
        return False
    if user.tenant_id is not None and attachment_tenant_id is not None:
        if user.tenant_id != attachment_tenant_id:
            return False
    return True

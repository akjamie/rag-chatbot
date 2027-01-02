"""Unit tests for Attachment-Aware Router gating and follow-up active-set resolution."""

from handler.agent.adaptive_router import resolve_attachment_route


def test_empty_resolved_ids_uses_legacy_router():
    decision = resolve_attachment_route(
        user_input="What is our deployment SOP?",
        request_attachment_ids=[],
        active_session_attachments=[],
    )
    assert decision["mode"] == "legacy"
    assert decision["resolved_ids"] == []


def test_non_empty_default_routes_to_direct_multimodal_chat():
    decision = resolve_attachment_route(
        user_input="Explain this error screenshot",
        request_attachment_ids=["att_1"],
        active_session_attachments=[],
    )
    assert decision["mode"] == "direct_multimodal"
    assert decision["skip_kb"] is True
    assert decision["resolved_ids"] == ["att_1"]


def test_follow_up_turn_without_request_ids_uses_active_session_set():
    decision = resolve_attachment_route(
        user_input="What about the second column?",
        request_attachment_ids=[],
        active_session_attachments=[
            {"attachment_id": "att_active", "filename": "q3.pdf", "toc_summary": "3 pages"}
        ],
    )
    assert decision["mode"] == "direct_multimodal"
    assert decision["resolved_ids"] == ["att_active"]


def test_attachment_plus_sop_intent_routes_to_hybrid_retrieval():
    decision = resolve_attachment_route(
        user_input="Compare this config against our deployment SOP",
        request_attachment_ids=["att_1"],
        active_session_attachments=[
            {"attachment_id": "att_1", "filename": "deploy.yaml", "toc_summary": "1 chunk"}
        ],
    )
    assert decision["mode"] == "hybrid"
    assert decision["skip_kb"] is False
    assert "deploy.yaml" in decision["retrieval_query"]

"""Unit tests for startup vision model capability probe (AC1, AC2)."""

from unittest.mock import MagicMock

from services.vision_probe import AttachmentFeatureState, run_startup_vision_probe


def test_probe_skipped_when_feature_flag_disabled():
    model = MagicMock()
    state = AttachmentFeatureState(enabled=False)

    result = run_startup_vision_probe(model=model, state=state, attachments_enabled=False)

    assert result is False
    assert state.enabled is False
    assert state.degraded is False
    assert state.probe_ran is False
    model.invoke.assert_not_called()


def test_probe_failure_soft_disables_attachments_without_raising():
    model = MagicMock()
    model.invoke.side_effect = RuntimeError("model does not support image_url")
    state = AttachmentFeatureState(enabled=True)

    result = run_startup_vision_probe(model=model, state=state, attachments_enabled=True)

    assert result is False
    assert state.enabled is False
    assert state.degraded is True
    assert state.probe_ran is True
    assert "image_url" in (state.reason or "")
    health = state.to_health_dict()
    assert health["status"] == "degraded"
    assert health["attachments_enabled"] is False


def test_probe_success_keeps_attachments_enabled():
    model = MagicMock()
    model.invoke.return_value = MagicMock(content="ok")
    state = AttachmentFeatureState(enabled=True)

    result = run_startup_vision_probe(model=model, state=state, attachments_enabled=True)

    assert result is True
    assert state.enabled is True
    assert state.degraded is False
    assert state.probe_ran is True
    call_args = model.invoke.call_args[0][0]
    assert len(call_args) == 1
    assert any(
        isinstance(part, dict) and part.get("type") == "image_url"
        for part in call_args[0].content
    )

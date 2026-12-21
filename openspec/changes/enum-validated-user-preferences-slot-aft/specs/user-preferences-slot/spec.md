# Spec: Enum-Validated User Preferences Slot

## Purpose
Allow bounded, prompt-injection-safe response preferences while keeping the core System Prompt read-only in version-controlled code.

## ADDED Requirements

### Requirement: Enum-validated UserPreferences schema and sandboxed slot
`QueryRequest` MUST accept an optional `preferences` object with strictly enum-validated fields (`style`: `concise|detailed|executive`, `language`: `auto|en|zh-CN`, `format`: `auto|bullets|table|steps`), and `ReActAgent` MUST assemble them into an isolated `<user_preferences>` slot after the read-only System Prompt.

#### Scenario: Valid structured preferences assemble into sandboxed slot
- **GIVEN** `preferences={"style": "concise", "language": "zh-CN", "format": "table"}`
- **WHEN** `build_user_preferences_slot` formats the prompt extension and `QueryRequest` validates the payload
- **THEN** the payload validates cleanly and produces a `<user_preferences>` block with non-override instructions, while arbitrary free-form values raise a validation error (`422`).

**Acceptance criteria**
- [ ] AC1: `QueryRequest.preferences` rejects arbitrary free-form strings (`422`) and `build_user_preferences_slot` wraps valid enums inside `<user_preferences>...</user_preferences>` (test: tests/handler/test_user_preferences_slot.py)

## Test Strategy
- Unit test in `tests/handler/test_user_preferences_slot.py` verifying strict enum validation, `<user_preferences>` block formatting, and non-override notice.

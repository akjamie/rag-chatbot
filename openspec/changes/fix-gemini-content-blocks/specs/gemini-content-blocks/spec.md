# Spec: gemini-content-blocks

## Purpose
Normalize `AIMessage.content` across `GenericQueryHandler` and handler tools via a shared `extract_text_content` utility so Gemini 4 list-structured content blocks (`[{"type": "text", "text": "..."}]`) never raise `AttributeError: 'list' object has no attribute 'strip'`.

## ADDED Requirements

### Requirement: Shared LLM Content Block Extraction
`utils.llm_content.extract_text_content` SHALL normalize `AIMessage`, `str`, `list` (of `dict` blocks or `str`), `dict`, and `None` into a plain `str`, extracting `"text"` blocks while excluding `"thinking"` blocks.

#### Scenario: Extract text from Gemini 4 list content blocks and plain strings
- **GIVEN** an `AIMessage` whose `.content` is `[{"type": "thinking", "thinking": "..."}, {"type": "text", "text": "greeting"}]`, a plain `str`, or `None`
- **WHEN** `extract_text_content(msg)` is called
- **THEN** it SHALL return `"greeting"` for the list blocks, the original string for `str`, and `""` for `None`.

**Acceptance criteria**
- [ ] AC1: `extract_text_content` handles `AIMessage(content=[...])`, `str`, `dict`, and `None` without raising and excludes `"thinking"` blocks (test: tests/handler/test_gemini_content_blocks.py)

### Requirement: GenericQueryHandler and Tools List-Content Resilience
`GenericQueryHandler` (`_route_query`, `_handle_greeting`) and handler tools (`HypotheticalAnswerGenerator`, `QueryExpander`, `ResponseCritic`, `ResponseFormatter`, `SuggestedQuestionsGenerator`) SHALL normalize LLM `.content` via `extract_text_content` before calling `.strip()`, `.lower()`, or returning text.

#### Scenario: GenericQueryHandler routes and greets with list-structured AIMessage.content
- **GIVEN** a mock/live LLM returning `AIMessage(content=[{"type": "text", "text": "greeting"}])`
- **WHEN** `GenericQueryHandler._route_query` and `_handle_greeting` execute
- **THEN** `_route_query` SHALL return `"greeting"` and `_handle_greeting` SHALL return a plain `str` without raising `AttributeError`.

#### Scenario: Handler tools return plain strings from list-structured AIMessage.content
- **GIVEN** an LLM returning `AIMessage(content=[{"type": "text", "text": "markdown"}])`
- **WHEN** `ResponseFormatter`, `QueryExpander`, `HypotheticalAnswerGenerator`, `ResponseCritic`, and `SuggestedQuestionsGenerator` process the response
- **THEN** all methods SHALL return normalized strings without raising `AttributeError`.

**Acceptance criteria**
- [ ] AC2: `GenericQueryHandler._route_query` and `_handle_greeting` succeed when `llm.invoke` returns list-structured `AIMessage.content` (test: tests/handler/test_gemini_content_blocks.py)
- [ ] AC3: `ResponseFormatter`, `QueryExpander`, `HypotheticalAnswerGenerator`, `ResponseCritic`, and `SuggestedQuestionsGenerator` handle list-structured `AIMessage.content` without `AttributeError` (test: tests/handler/test_gemini_content_blocks.py)

## Test Strategy
- Unit tests in `tests/handler/test_gemini_content_blocks.py` covering `extract_text_content`, `GenericQueryHandler`, and all 5 handler tools, plus full `pytest tests -v` and live E2E `/chat/completion` verification against `gemini-4-hydrogen`.

# Proposal: fix-gemini-content-blocks

## Why
Live E2E functional testing with `gemini-4-hydrogen` (LangChain `1.4.9` / `langchain-google-genai`) uncovered an `AttributeError: 'list' object has no attribute 'strip'` crash in `GenericQueryHandler._route_query` (`handler/generic_query_handler.py:311`) because Gemini 4 returns `AIMessage.content` as a list of structured content blocks (`[{"type": "text", "text": "..."}]`) rather than a plain `str`. Several downstream tools (`hypothetical_answer.py`, `query_expander.py`, `response_critic.py`, `response_formatter.py`, `suggested_questions_generator.py`) also assume `.content` is a `str`.

## What Changes
- **Shared Content Extractor (`utils/llm_content.py`)**: Add `extract_text_content(value: Any) -> str` to normalize `AIMessage`, `str`, `list` of content blocks, `dict`, and `None` into plain `str`.
- **Handler & Tool Normalization**: Replace direct `.content` / `.content.strip()` assumptions in `handler/generic_query_handler.py` and `handler/tools/` (`hypothetical_answer.py`, `query_expander.py`, `response_critic.py`, `response_formatter.py`, `suggested_questions_generator.py`) with `extract_text_content(...)`.
- **Gemini Model Config (`config/app.yaml`)**: Update `model: "gemini-2.0-flash-exp"` to `model: "gemini-4-hydrogen"`.
- **Tests (`tests/handler/test_gemini_content_blocks.py`)**: Unit tests covering `str`, `list[dict]`, `list[str]`, `thinking` + `text` blocks, `None`, and `GenericQueryHandler._route_query` / `_handle_greeting` / tool calls with list-structured `AIMessage.content`.

## Impact
- Affected components: `utils/llm_content.py`, `handler/generic_query_handler.py`, `handler/tools/*.py`, `config/app.yaml`, `tests/handler/test_gemini_content_blocks.py`.
- Backward compatibility: Plain `str` responses behave identically; zero breaking API changes.

# Clarifications: fix-gemini-content-blocks

> Requirement: "Fix AIMessage list content blocks handling for Gemini 4 across query handler and tools"
> Mode: no-grill (self-settled)

## Requirement
"Fix AIMessage list content blocks handling for Gemini 4 across query handler and tools"

## Settled decisions
1. **Shared Normalization Helper (`extract_text_content`)**: Add `extract_text_content(response_or_content: Any) -> str` in `utils/llm_content.py` (or `handler/utils/` — `utils/llm_content.py` keeps zero circular imports) that:
   - Accepts `AIMessage` (reading `.content`), `str`, `list` of content blocks (`{"type": "text", "text": "..."}` or plain `str`), `dict` (`{"text": "..."}`), or `None`.
   - Extracts and joins all `"text"` parts (skipping non-text blocks such as `"thinking"` unless no `"text"` block is present, or joining only `"text"` blocks; if `content` is `None`, returns `""`).
   - Returns a stripped `str` (or raw joined `str` with `.strip()` applied at call sites).
2. **Call Sites to Update**:
   - `handler/generic_query_handler.py` (`_route_query`, `_handle_greeting`, and any direct `.content.strip()`).
   - `handler/tools/hypothetical_answer.py`, `handler/tools/query_expander.py`, `handler/tools/response_critic.py`, `handler/tools/response_formatter.py`, `handler/tools/suggested_questions_generator.py`.
3. **Config Update (`config/app.yaml`)**: Update default Gemini model from `gemini-2.0-flash-exp` to `gemini-4-hydrogen` as requested.
4. **Backward Compatibility**: Plain `str` `.content` values continue to behave identically.

## Open questions
(none)

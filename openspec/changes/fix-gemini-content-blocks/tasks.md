# Tasks: fix-gemini-content-blocks

- [ ] 1.1 Create `utils/llm_content.py` with `extract_text_content(value: Any) -> str` handling `AIMessage`, `str`, `list` blocks, `dict`, and `None`. (test: tests/handler/test_gemini_content_blocks.py)
- [ ] 1.2 Update `handler/generic_query_handler.py`, `handler/tools/hypothetical_answer.py`, `handler/tools/query_expander.py`, `handler/tools/response_critic.py`, `handler/tools/response_formatter.py`, `handler/tools/suggested_questions_generator.py`, and `config/app.yaml` (`gemini-4-hydrogen`). (test: tests/handler/test_gemini_content_blocks.py)
- [ ] 1.3 Add unit tests in `tests/handler/test_gemini_content_blocks.py` and run full `pytest tests -v`. (test: tests/handler/test_gemini_content_blocks.py)

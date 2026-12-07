# Technical Design: fix-gemini-content-blocks

> Requirement: "Fix AIMessage list content blocks handling for Gemini 4 across query handler and tools"

## 1. Context & Background
Modern Gemini models (`gemini-4-hydrogen`) via `langchain-google-genai` return `AIMessage.content` as a `list` of block dicts (e.g. `[{"type": "text", "text": "greeting"}]`, optionally preceded by `"thinking"` blocks) instead of `str`. Direct `.content.strip()` raises `AttributeError: 'list' object has no attribute 'strip'`.

## 2. System Architecture & Component Interaction
```mermaid
flowchart LR
  LLM["Gemini 4 (AIMessage.content: str | list[dict|str] | None)"] --> EXT["utils.llm_content.extract_text_content()"]
  EXT --> GQH["GenericQueryHandler (_route_query, _handle_greeting)"]
  EXT --> TOOLS["Tools (QueryExpander, HypotheticalAnswer, Critic, Formatter, SuggestedQuestions)"]
```

## 3. Interface Contracts & Data Models
- `utils/llm_content.py`:
  - `extract_text_content(value: Any) -> str`:
    - If `hasattr(value, "content")`: unwrap `value = value.content`.
    - If `value is None`: return `""`.
    - If `isinstance(value, str)`: return `value`.
    - If `isinstance(value, dict)`: return `str(value.get("text") or value.get("content") or "")`.
    - If `isinstance(value, list)`: collect text from `str` elements and `dict` elements where `block.get("type", "text") == "text"` (or `"text" in block` when `type` is not `"thinking"`), join with `""` (or `"\n"` if needed — joining `""` preserves chunked text blocks cleanly), and return `str`.
    - Fallback: `str(value)`.

## 4. Security & Governance
- Prevents unhandled `500 Internal Server Error` crashes on Gemini 4 responses without exposing internal tracebacks.

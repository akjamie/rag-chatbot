# Technical Design: fix-reactagent-tooldescription-args-mism

## Architecture & Component Interaction

```mermaid
sequenceDiagram
    participant UI as rag-chatbot-ui
    participant API as FastAPI /chat/stream
    participant QH as QueryHandler
    participant Agent as ReActAgent / LangGraphRAGAgent
    participant Tools as BaseTool Subclasses

    UI->>API: POST /chat/stream { user_input, debug }
    API->>QH: handle_stream(..., debug=debug)
    QH-->>UI: event: status (routing)
    alt debug == true
        QH-->>UI: event: trace (node=router, phase=start)
    end
    QH->>QH: _route_query() normalized -> GREETING | DOMAIN
    alt debug == true
        QH-->>UI: event: trace (node=router, phase=end, model, output, duration_ms)
    end
    alt route == GREETING
        QH->>QH: _process_greeting_query()
        QH-->>UI: event: token / final / done
    else route == DOMAIN
        QH-->>UI: event: status (retrieving)
        QH->>Agent: init tools via desc.args (Dict[str, ToolArgument])
        Agent->>Tools: run(...)
        alt debug == true
            QH-->>UI: event: trace (node=tool/llm, phase=start|end|error, input, output, duration_ms)
        end
        QH-->>UI: event: token / final / (error) / done
    end
```

## Interface Contracts & Schemas

### 1. Canonical `ToolDescription` & `ReActAgent` Schema Conversion
- `ToolDescription` (`handler/tools/base_tool.py`):
  - `args: Dict[str, ToolArgument]`
  - `return_type: str`
- `ReActAgent._create_args_schema(self, args: Dict[str, ToolArgument]) -> Type[BaseModel]`:
  - Iterates `args.items()` (`arg_name, arg_spec`).
  - Maps `arg_spec.type` to Python types (`str`, `int`, `float`, `bool`, `list`, `dict`, `QuestionContext`, `CitationContext`).
  - Uses `(Optional[python_type], None)` when `arg_spec.optional` is `True`, else `(python_type, ...)`.
- `citation_extractor.py` & `suggested_questions_generator.py`:
  - Migrate from `arguments=[ToolArgument(name="context", ...)]` to `args={"context": ToolArgument(description=..., type=..., example=...)}` and `return_type=...`.

### 2. Greeting Routing Normalization
- `QueryHandler._route_query(...)` normalizes the extracted LLM route string (`.strip().upper()`, matching `"GREETING"` prefix/token) and handles common conversational greetings without falling through to retrieval.

### 3. `/chat/stream` Request & SSE `event: trace` Contract
- Request (`ChatRequest` in `app.py`):
  ```json
  {
    "user_input": "string",
    "debug": false
  }
  ```
- SSE `event: trace` payload (emitted **only** when `debug=true`):
  ```json
  {
    "trace_id": "string",
    "node": "router | retriever | reranker | llm | response_critic | error",
    "phase": "start | end | error",
    "model": "gemini-4-hydrogen | null",
    "tool": "document_retriever | null",
    "input": {},
    "output": {},
    "duration_ms": 124,
    "request_id": "string | null"
  }
  ```
- Standard `event: status`, `event: token`, `event: final`, `event: error`, and `event: done` frames remain unchanged. Error payloads in `event: error` remain sanitized.

## Security & Operational NFRs
- `event: trace` frames are suppressed when `debug` is `false` or omitted, preventing internal prompt/tool payload exposure in Standard Mode.
- Trace `input`/`output` summaries truncate oversized document text (e.g., max 500 chars per preview) to avoid bloating SSE frames.

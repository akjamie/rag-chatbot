# Technical Design: fix-reactagent-tooldescription-args-mism

## Architecture & Component Interaction

`QueryHandler.handle_stream` executes `handle_async` inside an `asyncio.create_task` and polls `asyncio.wait({task}, timeout=0.05)`. To emit real-time per-node `event: trace` frames without blocking until `handle_async` completes, `handle_stream` creates an `asyncio.Queue` when `debug_active` is `True` and passes a thread-safe `trace_callback` (`loop.call_soon_threadsafe(queue.put_nowait, frame)`) into `handle_async`. `handle_async` binds that callback to a `contextvars.ContextVar` (propagating automatically across `asyncio.to_thread` in Python 3.12), so `ReActAgent._convert_to_langchain_tools`'s tool-call wrapper (and `LangGraphRAGAgent` if enabled) emits `node: "retriever"` / `node: "llm"` frames without altering `BaseTool.run` signatures. On every polling tick (and once after `task` finishes), `handle_stream` drains `queue` and `yield`s `self._format_sse("trace", frame)`.

```mermaid
sequenceDiagram
    participant UI as rag-chatbot-ui
    participant Route as api/chat_routes.py (stream_query)
    participant Stream as QueryHandler.handle_stream
    participant Queue as asyncio.Queue (trace_queue)
    participant Async as QueryHandler.handle_async
    participant Agent as ReActAgent / BaseTool

    UI->>Route: POST /chat/stream { QueryRequest: user_input, debug }
    Route->>Stream: handle_stream(..., debug=request.debug)
    Stream-->>UI: event: status (routing)
    Stream->>Async: create_task(handle_async(..., trace_callback))
    Async->>Queue: trace(node=router, phase=start)
    Async->>Async: _route_query() + _normalize_route()
    Async->>Queue: trace(node=router, phase=end, model, output, duration_ms)
    loop Every 50ms while task running
        Stream->>Queue: drain()
        Queue-->>Stream: trace frames
        Stream-->>UI: event: trace (trace.v1)
    end
    alt route == GREETING
        Async->>Async: _process_greeting_query()
        Async->>Queue: trace(node=llm, phase=start|end, model, duration_ms)
    else route == DOMAIN
        Async->>Agent: init tools via desc.args (Dict[str, ToolArgument])
        Agent->>Queue: trace(node=retriever, phase=start|end, tool, input, output, duration_ms)
        Async->>Queue: trace(node=llm, phase=start|end, model, duration_ms)
    end
    Stream-->>UI: event: token / final / (trace error + event: error) / done
```

## Interface Contracts & Schemas

### 1. Canonical `ToolDescription` & `ReActAgent` Schema Conversion
- `ToolDescription` (`handler/tools/base_tool.py`): `args: Dict[str, ToolArgument]`, `return_type: str`.
- `ReActAgent._create_args_schema(self, args: Dict[str, ToolArgument]) -> Type[BaseModel]`:
  - Iterates `args.items()` (`arg_name, arg_spec`).
  - Maps `arg_spec.type` to Python types (`str`, `int`, `float`, `bool`, `list`, `dict`, `QuestionContext`, `CitationContext`).
  - Uses `(Optional[python_type], None)` when `arg_spec.optional` is `True`, else `(python_type, ...)`.
- `handler/tools/citation_extractor.py` & `handler/tools/suggested_questions_generator.py`:
  - Migrate from `arguments=[ToolArgument(name="context", ...)]` to `args={"context": ToolArgument(description=..., type=..., example=...)}` and `return_type=...`.

### 2. Greeting Normalization Rule (`_normalize_route`)
- `_normalize_route(raw_route: str) -> str`:
  1. Strip leading/trailing whitespace and uppercase (`text = (raw_route or "").strip().upper()`).
  2. Strip leading markdown/punctuation characters (`*`, `` ` ``, `_`, `-`, `#`, `>`, whitespace).
  3. Match the leading alphabetic/underscore token via `re.match(r"^[A-Z_]+", stripped)`.
  4. Return `"GREETING"` if the leading token is `"GREETING"` (handling `"greeting"`, `"  Greeting  "`, `"**GREETING**"`, ``"`GREETING`"``, `"GREETING."`, `"GREETING\n"`, `"GREETING: yes"`), otherwise return the normalized token or `"DOMAIN_QUERY"`.

### 3. `/chat/stream` Request & Shared `trace.v1` Wire Contract
- Request (`QueryRequest` in `api/chat_routes.py`):
  ```json
  {
    "user_input": "string",
    "debug": false
  }
  ```
- `trace_id`: per-turn identifier (`request_id` if supplied, else `get_id()`), identical across all `event: trace` frames in the same `/chat/stream` turn.
- Shared `event: trace` schema (`schema_version: "trace.v1"`, emitted **only** when `request.debug is True` and server gating allows it):
  ```json
  {
    "schema_version": "trace.v1",
    "trace_id": "string",
    "node": "router | retriever | llm | error",
    "phase": "start | end | error",
    "model": "<model_id> | null",
    "tool": "document_retriever | null",
    "input": {},
    "output": {},
    "duration_ms": 124,
    "request_id": "string | null"
  }
  ```
- Field rules:
  - `node="router"` / `node="llm"`: `model` is populated (e.g., configured `chatllm` model ID), `tool` is `null`.
  - `node="retriever"`: `tool` is populated (e.g., `"document_retriever"`), `model` is `null`.
  - `node="error"`, `phase="error"`: all `trace.v1` fields are present (`model: null`, `tool: null`, `input: {}`, `output: {"error_type": "<ExceptionClass>", "error_message": "<redacted>"}`, `duration_ms`).
- Existing `status`, `token`, `final`, `error`, and `done` SSE frames remain backward-compatible; `event: error` remains sanitized.

## Security & Operational NFRs
- **Server-side Debug Gating (Fail-Closed)**: `features.debug_trace_enabled` defaults to **`False`** in code when omitted or unset in config; only local/dev `config/app.yaml` explicitly sets `features.debug_trace_enabled: true`, ensuring production deployments never expose trace payloads unless explicitly enabled.
- **Redaction & Bounded Payloads**: A trace sanitizer redacts secret keys (`authorization`, `api_key`, `token`, `password`, `secret`), Bearer tokens, and email/phone PII patterns before truncating string values to 500 characters.

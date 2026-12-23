"""TDD tests for the canonical ToolDescription.args wiring, greeting routing,
and gated/redacted ``trace.v1`` SSE telemetry on ``/chat/stream``.
"""

import asyncio
import json
from unittest.mock import Mock, patch

import pytest

from handler.tools.base_tool import ToolArgument, ToolCategory, ToolDescription


class _FakeConfig:
    """Small deterministic config double for handler/agent unit tests."""

    def __init__(self, *, debug_trace_enabled: bool = False):
        self.debug_trace_enabled = debug_trace_enabled
        self._settings = {
            "features.debug_trace_enabled": debug_trace_enabled,
            "features.citations_enabled": True,
            "features.async_critic": False,
            "search.web_search_enabled": True,
            "search.rerank_enabled": False,
            "search.graph_search_enabled": False,
            "search.top_k": 3,
            "search.relevance_threshold": 0.5,
            "search.query_expansion_enabled": False,
            "search.hypothetical_answer_enabled": False,
            "search.tools.document_retriever.enabled": True,
            "search.tools.tavily_web_search.enabled": True,
            "agent.verbose": False,
            "agent.max_iterations": 2,
        }

    def get_query_config(self, key=None, default=None):
        if key is None:
            return dict(self._settings)
        return self._settings.get(key, default)

    def get_model(self, name):
        return Mock(name=f"model:{name}")

    def get_vector_store(self):
        return Mock(name="vector_store")

    def get_nlp_spacy(self):
        return Mock(name="nlp")

    def get_db_manager(self):
        return Mock(name="db_manager")


class _DummyEnabledTool:
    """Minimal enabled BaseTool-compatible tool exposing canonical ``args``."""

    _name = "dummy"
    _args = {"query": ToolArgument(description="query", type="str", example="q", optional=False)}

    def __init__(self, config):
        self.config = config

    @property
    def description(self) -> ToolDescription:
        return ToolDescription(
            name=self._name,
            description=f"{self._name} tool",
            category=ToolCategory.OTHERS,
            args=dict(self._args),
            return_type="List[Dict[str, Any]]",
        )

    def is_enabled(self) -> bool:
        return True

    def run(self, query=None, **kwargs):
        return [{"query": query or kwargs.get("query")}]


class _DummyDocumentRetriever(_DummyEnabledTool):
    _name = "document_retriever"


class _DummyTavilyWebSearch(_DummyEnabledTool):
    _name = "tavily_web_search"


@pytest.fixture
def fake_config():
    return _FakeConfig()


@pytest.fixture
def debug_config():
    return _FakeConfig(debug_trace_enabled=True)


def _parse_sse(events):
    """Return [(event_name, json_payload), ...] from formatted SSE strings."""
    parsed = []
    for raw in events:
        lines = [line for line in raw.split("\n") if line]
        event = lines[0].split(":", 1)[1].strip()
        data = json.loads(lines[1].split(":", 1)[1].strip())
        parsed.append((event, data))
    return parsed


def _make_stream_handler(config):
    from handler.generic_query_handler import QueryHandler

    handler = QueryHandler.__new__(QueryHandler)
    handler.logger = Mock()
    handler.config = config
    handler.llm = Mock(model_name="test-chat-model")
    handler.conversation_helper = Mock()
    return handler


# ---------------------------------------------------------------------------
# AC1 / AC2: Canonical ToolDescription.args schema conversion
# ---------------------------------------------------------------------------

def test_react_agent_wires_tools_from_canonical_args(fake_config):
    """AC1: ReActAgent consumes desc.args (Dict[str, ToolArgument]) without AttributeError."""
    from handler.agent import react_agent

    with patch.object(react_agent, "DocumentRetriever", _DummyDocumentRetriever), \
         patch.object(react_agent, "TavilyWebSearch", _DummyTavilyWebSearch), \
         patch.object(react_agent, "ConversationHistoryRepository", Mock()), \
         patch.object(react_agent, "ConversationHistoryHelper", Mock()), \
         patch.object(react_agent, "initialize_agent", Mock(return_value=Mock())):
        agent = react_agent.ReActAgent(llm=Mock(model_name="test-llm"), config=fake_config)

    assert agent.tools, "ReActAgent should wire at least one enabled tool"
    names = {tool.name for tool in agent.tools}
    assert "document_retriever" in names

    # Each LangChain tool exposes a Pydantic schema derived from desc.args.
    retriever_tool = next(t for t in agent.tools if t.name == "document_retriever")
    assert "query" in retriever_tool.args

    schema = agent._create_args_schema(agent.tool_map["document_retriever"].description.args)
    assert "query" in schema.model_fields


def test_citation_and_question_tools_expose_args_contract(fake_config):
    """AC2: CitationExtractor/SuggestedQuestionsGenerator descriptions use args + return_type."""
    from handler.tools.citation_extractor import CitationExtractor
    from handler.tools.suggested_questions_generator import SuggestedQuestionsGenerator

    citation_desc = CitationExtractor(fake_config).description
    question_desc = SuggestedQuestionsGenerator(Mock(), fake_config).description

    for desc in (citation_desc, question_desc):
        assert isinstance(desc, ToolDescription)
        assert isinstance(desc.args, dict)
        assert desc.args, "tool must declare at least one argument"
        assert all(isinstance(arg, ToolArgument) for arg in desc.args.values())
        assert isinstance(desc.return_type, str) and desc.return_type

    assert "context" in citation_desc.args
    assert "context" in question_desc.args


# ---------------------------------------------------------------------------
# AC3: Normalized greeting routing
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "raw_route",
    [
        "greeting",
        "  Greeting  ",
        "**GREETING**",
        "`GREETING`",
        "GREETING.",
        "GREETING\n",
        "GREETING: yes",
    ],
)
def test_handle_async_normalizes_greeting_router_output(fake_config, raw_route):
    """AC3: decorated/case-varied router output routes to greeting, never to retrieval."""
    from unittest.mock import AsyncMock

    from handler.generic_query_handler import QueryHandler

    handler = QueryHandler.__new__(QueryHandler)
    handler.logger = Mock()
    handler.config = fake_config
    handler.llm = Mock()
    handler._route_query = Mock(return_value=raw_route)
    handler._process_greeting_query = Mock(
        return_value={"answer": "hi", "citations": [], "suggested_questions": [], "metadata": {}}
    )
    handler._process_domain_query_async = AsyncMock(side_effect=AssertionError("retrieval must be skipped"))

    response = asyncio.run(handler.handle_async("Hello, who are you?", "u1", "s1", "r1"))

    assert response["answer"] == "hi"
    handler._process_greeting_query.assert_called_once()
    handler._process_domain_query_async.assert_not_awaited()


def test_route_query_normalizes_llm_content(fake_config):
    """AC3: _route_query itself normalizes raw LLM content before returning."""
    from handler.generic_query_handler import QueryHandler

    handler = QueryHandler.__new__(QueryHandler)
    handler.logger = Mock()
    handler.config = fake_config
    handler.llm = Mock()
    handler.llm.invoke.return_value = Mock(content="  **greeting**  ")
    handler.semantic_router_prompt = Mock()
    handler.semantic_router_prompt.format.return_value = "route this"

    assert handler._route_query("Hello", "u1", "s1", "r1") == "GREETING"


@pytest.mark.parametrize("raw_route", ["", "   ", "\n"])
def test_route_query_defaults_unknown_to_domain(fake_config, raw_route):
    from handler.generic_query_handler import QueryHandler

    handler = QueryHandler.__new__(QueryHandler)
    handler.logger = Mock()
    handler.config = fake_config
    handler.llm = Mock()
    handler.llm.invoke.return_value = Mock(content=raw_route)
    handler.semantic_router_prompt = Mock()
    handler.semantic_router_prompt.format.return_value = "route this"

    assert handler._route_query("q", "u1", "s1", "r1") == "DOMAIN_QUERY"


# ---------------------------------------------------------------------------
# AC4 / AC5 / AC6: Opt-in gated, redacted trace.v1 SSE events
# ---------------------------------------------------------------------------

def test_debug_stream_emits_redacted_trace_v1_frames(debug_config):
    """AC4: debug=true emits trace.v1 frames for router/retriever/llm with redaction."""
    from handler import trace as trace_mod

    handler = _make_stream_handler(debug_config)
    handler._route_query = Mock(return_value="DOMAIN_QUERY")

    async def fake_domain(*args, **kwargs):
        trace_mod.emit_trace(
            node="retriever",
            phase="start",
            tool="document_retriever",
            input={"query": "hello", "api_key": "sk-live-123", "email": "alice@example.com"},
        )
        await asyncio.sleep(0)
        trace_mod.emit_trace(
            node="retriever",
            phase="end",
            tool="document_retriever",
            output={"docs": ["x" * 700], "authorization": "Bearer abc.def"},
            duration_ms=5,
        )
        return {"answer": "ok", "citations": [], "suggested_questions": [], "metadata": {}}

    handler._process_domain_query_async = fake_domain

    async def collect():
        return [e async for e in handler.handle_stream("Hello", "u1", "s1", "r1", debug=True)]

    parsed = _parse_sse(asyncio.run(collect()))
    traces = [payload for event, payload in parsed if event == "trace"]

    assert traces, "debug stream must emit trace frames"
    assert {"router", "retriever", "llm"} <= {frame["node"] for frame in traces}

    required = {
        "schema_version", "trace_id", "node", "phase", "model", "tool",
        "input", "output", "duration_ms", "request_id",
    }
    for frame in traces:
        assert required <= set(frame)
        assert frame["schema_version"] == "trace.v1"
        assert frame["trace_id"] == "r1"
        assert frame["request_id"] == "r1"
        assert isinstance(frame["duration_ms"], int)

    raw_traces = json.dumps(traces)
    assert "sk-live-123" not in raw_traces
    assert "alice@example.com" not in raw_traces
    assert "abc.def" not in raw_traces
    assert "[REDACTED]" in raw_traces
    retriever_end = next(f for f in traces if f["node"] == "retriever" and f["phase"] == "end")
    assert retriever_end["tool"] == "document_retriever"
    assert retriever_end["model"] is None
    assert len(retriever_end["output"]["docs"][0]) <= 500

    # Backward-compatible non-trace events still flow.
    event_names = [event for event, _ in parsed]
    assert "status" in event_names
    assert "final" in event_names
    assert event_names[-1] == "done"


def test_react_agent_tool_wrapper_emits_retriever_trace(debug_config):
    """AC4: ReActAgent's tool wrapper emits retriever frames via ContextVar callback."""
    from handler import trace as trace_mod
    from handler.agent import react_agent

    frames = []
    tokens = trace_mod.set_trace_context(frames.append, trace_id="t1", request_id="r1")
    try:
        with patch.object(react_agent, "DocumentRetriever", _DummyDocumentRetriever), \
             patch.object(react_agent, "TavilyWebSearch", _DummyTavilyWebSearch), \
             patch.object(react_agent, "ConversationHistoryRepository", Mock()), \
             patch.object(react_agent, "ConversationHistoryHelper", Mock()), \
             patch.object(react_agent, "initialize_agent", Mock(return_value=Mock())):
            agent = react_agent.ReActAgent(llm=Mock(model_name="test-llm"), config=debug_config)

        tool = next(t for t in agent.tools if t.name == "document_retriever")
        tool.invoke({"query": "hello"})
    finally:
        trace_mod.reset_trace_context(tokens)

    nodes = [(f["node"], f["phase"]) for f in frames]
    assert ("retriever", "start") in nodes
    assert ("retriever", "end") in nodes
    assert all(f["trace_id"] == "t1" for f in frames)


@pytest.mark.parametrize("debug_flag,server_enabled", [(False, True), (False, False), (True, False)])
def test_stream_omits_trace_frames_when_disabled(fake_config, debug_flag, server_enabled):
    """AC5: debug=false/omitted or server-side gating off emits zero trace frames."""
    fake_config.debug_trace_enabled = server_enabled
    fake_config._settings["features.debug_trace_enabled"] = server_enabled
    handler = _make_stream_handler(fake_config)
    handler._route_query = Mock(return_value="DOMAIN_QUERY")

    async def fake_domain(*args, **kwargs):
        return {"answer": "ok", "citations": [], "suggested_questions": [], "metadata": {}}

    handler._process_domain_query_async = fake_domain

    async def collect():
        return [e async for e in handler.handle_stream("Hello", "u1", "s1", "r1", debug=debug_flag)]

    parsed = _parse_sse(asyncio.run(collect()))
    assert not [payload for event, payload in parsed if event == "trace"]
    assert parsed[-1][0] == "done"

    # Omitted debug argument is also fail-closed.
    async def collect_omitted():
        return [e async for e in handler.handle_stream("Hello", "u1", "s1", "r1")]

    omitted = _parse_sse(asyncio.run(collect_omitted()))
    assert not [payload for event, payload in omitted if event == "trace"]


def test_stream_route_forwards_debug_flag():
    """AC4: /chat/stream clamps debug=False for non-admins and forwards QueryRequest.debug for admins."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from api.auth import AuthUser, get_current_user
    from api.chat_routes import router

    app = FastAPI()
    app.include_router(router)
    client = TestClient(app)

    captured = {}

    async def fake_stream(**kwargs):
        captured.update(kwargs)
        yield 'event: done\ndata: {}\n\n'

    # Non-admin user: debug=True is clamped server-side to False
    app.dependency_overrides[get_current_user] = lambda: AuthUser(user_id="u1", role="user", auth_mode="oidc")
    with patch("api.chat_routes.base_config") as mock_cfg, \
         patch("api.chat_routes.QueryHandler") as MockHandler:
        mock_cfg.get_model.return_value = Mock()
        mock_cfg.get_vector_store.return_value = Mock()
        MockHandler.return_value.handle_stream = fake_stream
        resp_user = client.post(
            "/stream",
            json={"user_input": "hello", "debug": True},
            headers={"X-User-Id": "u1"},
        )
    assert resp_user.status_code == 200
    assert captured.get("debug") is False

    # Admin user: debug=True is forwarded; omitted defaults to False
    captured.clear()
    app.dependency_overrides[get_current_user] = lambda: AuthUser(user_id="admin-1", role="admin", auth_mode="oidc")
    with patch("api.chat_routes.base_config") as mock_cfg, \
         patch("api.chat_routes.QueryHandler") as MockHandler:
        mock_cfg.get_model.return_value = Mock()
        mock_cfg.get_vector_store.return_value = Mock()
        MockHandler.return_value.handle_stream = fake_stream
        resp_admin = client.post(
            "/stream",
            json={"user_input": "hello", "debug": True},
            headers={"X-User-Id": "admin-1"},
        )
    assert resp_admin.status_code == 200
    assert captured.get("debug") is True

    captured.clear()
    with patch("api.chat_routes.base_config") as mock_cfg, \
         patch("api.chat_routes.QueryHandler") as MockHandler:
        mock_cfg.get_model.return_value = Mock()
        mock_cfg.get_vector_store.return_value = Mock()
        MockHandler.return_value.handle_stream = fake_stream
        resp_default = client.post(
            "/stream",
            json={"user_input": "hello"},
            headers={"X-User-Id": "admin-1"},
        )

    assert resp_default.status_code == 200
    assert captured.get("debug") is False


def test_debug_stream_emits_error_trace_before_sanitized_error(debug_config):
    """AC6: streaming exceptions emit an error trace frame before the sanitized error event."""
    handler = _make_stream_handler(debug_config)
    handler._route_query = Mock(return_value="DOMAIN_QUERY")

    async def failing_domain(*args, **kwargs):
        raise RuntimeError("boom api_key=sk-secret-999")

    handler._process_domain_query_async = failing_domain

    async def collect():
        return [e async for e in handler.handle_stream("Hello", "u1", "s1", "r1", debug=True)]

    events = asyncio.run(collect())
    parsed = _parse_sse(events)
    event_names = [event for event, _ in parsed]

    trace_indices = [i for i, (event, _) in enumerate(parsed) if event == "trace" and parsed[i][1].get("node") == "error"]
    error_index = event_names.index("error")
    assert trace_indices, "expected a terminal error trace frame"
    assert trace_indices[0] < error_index

    error_frame = parsed[trace_indices[0]][1]
    assert error_frame["schema_version"] == "trace.v1"
    assert error_frame["node"] == "error"
    assert error_frame["phase"] == "error"
    assert error_frame["trace_id"] == "r1"
    assert error_frame["output"]["error_type"] == "RuntimeError"
    assert "sk-secret-999" not in json.dumps(error_frame)
    assert "[REDACTED]" in json.dumps(error_frame)

    # User-facing error payload stays sanitized and never leaks the exception text.
    assert "sk-secret-999" not in json.dumps(events)
    assert event_names[-1] == "done"


def test_debug_trace_enabled_fail_closed_and_env_override(monkeypatch):
    """AC5: features.debug_trace_enabled honors app.yaml and RAG_DEBUG_TRACE_ENABLED env overrides."""
    from config.common_settings import CommonConfig

    monkeypatch.delenv("RAG_DEBUG_TRACE_ENABLED", raising=False)
    cfg = CommonConfig()
    cfg.get_query_config.cache_clear()
    # app.yaml enables lightweight backend trace capture by default (Option C);
    # live SSE debug frames remain gated on user.role == "admin".
    assert cfg.get_query_config(None)["features"]["debug_trace_enabled"] is True
    assert cfg.get_query_config("features.debug_trace_enabled", False) is True

    monkeypatch.setenv("RAG_DEBUG_TRACE_ENABLED", "false")
    cfg.get_query_config.cache_clear()
    assert cfg.get_query_config(None)["features"]["debug_trace_enabled"] is False
    assert cfg.get_query_config("features.debug_trace_enabled", True) is False

    monkeypatch.setenv("RAG_DEBUG_TRACE_ENABLED", "true")
    cfg.get_query_config.cache_clear()
    assert cfg.get_query_config(None)["features"]["debug_trace_enabled"] is True
    assert cfg.get_query_config("features.debug_trace_enabled", False) is True



"""Tests for Gemini 4 AIMessage list content block normalization across query handler and tools."""

from types import SimpleNamespace
from unittest.mock import MagicMock

from langchain_core.messages import AIMessage

from utils.llm_content import extract_text_content


def test_extract_text_content_handles_str_list_blocks_dict_and_none():
    """AC1: extract_text_content normalizes AIMessage, str, list blocks (excluding thinking), dict, and None."""
    assert extract_text_content("  hello world  ") == "  hello world  "
    assert extract_text_content(None) == ""
    assert extract_text_content({"type": "text", "text": "from dict"}) == "from dict"
    assert extract_text_content({"content": "hello"}) == "hello"
    assert extract_text_content([{"type": "unknown_block", "foo": "bar"}, {"type": "text", "text": "ok"}]) == "ok"
    assert extract_text_content({"type": "thinking", "thinking": "secret"}) == ""
    assert extract_text_content(object()) == ""

    msg_blocks = AIMessage(
        content=[
            {"type": "thinking", "thinking": "internal chain of thought"},
            {"type": "text", "text": "Hello"},
            {"type": "text", "text": "World"},
        ]
    )
    assert extract_text_content(msg_blocks) == "Hello\nWorld"

    assert extract_text_content(["foo", "bar"]) == "foo\nbar"
    assert extract_text_content(AIMessage(content="plain")) == "plain"


def test_generic_query_handler_routes_and_greets_with_list_content():
    """AC2: QueryHandler._route_query, _handle_greeting, and _process_greeting_query handle Gemini list blocks."""
    from handler.generic_query_handler import QueryHandler

    qh = QueryHandler.__new__(QueryHandler)
    qh.logger = MagicMock()
    qh.llm = MagicMock()
    qh.conversation_helper = MagicMock()
    qh.llm.invoke.side_effect = [
        AIMessage(content=[{"type": "thinking", "thinking": "..."}, {"type": "text", "text": "greeting\n"}]),
        AIMessage(content=[{"type": "text", "text": "Hello! How can I help?"}]),
    ]
    qh.semantic_router_prompt = "Route: {user_input}"

    route = qh._route_query("hi", "u1", "s1", "r1")
    assert route == "GREETING"

    greeting_res = qh._handle_greeting("hi", "u1", "s1", "r1")
    assert greeting_res.answer == "Hello! How can I help?"


def test_handler_tools_handle_list_content_blocks():
    """AC3: All handler tools normalize list-structured AIMessage.content into plain strings."""
    from handler.tools.hypothetical_answer import HypotheticalAnswerGenerator
    from handler.tools.query_expander import QueryExpander
    from handler.tools.response_critic import ResponseCritic
    from handler.tools.response_formatter import ResponseFormatter
    from handler.tools.suggested_questions_generator import SuggestedQuestionsGenerator, QuestionContext

    mock_llm = MagicMock()
    mock_cfg = MagicMock()
    mock_cfg.get_model.return_value = mock_llm

    # ResponseFormatter: exercise _confirm_format_llm (returns non-fallback "code" to prove extract_text_content ran)
    mock_llm.invoke.return_value = AIMessage(content=[{"type": "text", "text": "code\n"}])
    fmt = ResponseFormatter(llm=mock_llm, config=mock_cfg)
    assert fmt._confirm_format_llm("```python\nprint(1)\n```", "How to deploy?") == "code"

    # QueryExpander (PR #24 initializes self.logger in QueryExpander.__init__)
    mock_llm.invoke.return_value = AIMessage(content=[{"type": "text", "text": "expanded query 1\nexpanded query 2"}])
    qe = QueryExpander(llm=mock_llm, config=mock_cfg)
    expanded = qe.run("deploy")
    assert expanded == ["expanded query 1", "expanded query 2"]

    # HypotheticalAnswerGenerator
    mock_llm.invoke.return_value = AIMessage(content=[{"type": "text", "text": "Hypothetical answer."}])
    ha = HypotheticalAnswerGenerator(config=mock_cfg)
    ha.logger = MagicMock()
    assert ha.run("deploy") == "Hypothetical answer."

    # ResponseCritic: test BOTH _critique_response and _enhance_response
    rc = ResponseCritic.__new__(ResponseCritic)
    rc.llm = mock_llm
    rc.logger = MagicMock()
    mock_llm.invoke.return_value = AIMessage(content=[{"type": "text", "text": "- Missing details\n- Clarify SLA"}])
    assert rc._critique_response("q", "orig", {"documents": [SimpleNamespace(content="doc", metadata={})]}) == [
        "- Missing details",
        "- Clarify SLA",
    ]
    mock_llm.invoke.return_value = AIMessage(content=[{"type": "text", "text": "- Improve clarity"}])
    assert rc._enhance_response("q", "orig", {"documents": [SimpleNamespace(content="doc", metadata={})]}, ["- Improve clarity"]) == "- Improve clarity"

    # SuggestedQuestionsGenerator: non-vacuous assertion on actual generated question
    mock_llm.invoke.return_value = AIMessage(content=[{"type": "text", "text": "1. How does Qdrant RRF work?"}])
    sq = SuggestedQuestionsGenerator.__new__(SuggestedQuestionsGenerator)
    sq.enabled = True
    sq.llm = mock_llm
    sq.logger = MagicMock()
    sq.max_questions = 3
    sq.prompt_template = "{original_query} {answer_content} {sources} {chat_history}"
    ctx = QuestionContext(original_query="q", answer_content="ans", sources=[{"content": "Qdrant RRF docs"}], chat_history=None)
    questions = sq.run(ctx)
    assert len(questions) == 1
    assert "How does Qdrant RRF work?" in questions[0]

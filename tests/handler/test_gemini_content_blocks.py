"""Tests for Gemini 4 AIMessage list content block normalization across query handler and tools."""

from types import SimpleNamespace
from unittest.mock import MagicMock

from langchain_core.documents import Document
from langchain_core.messages import AIMessage

from utils.llm_content import extract_text_content


def test_extract_text_content_handles_str_list_blocks_dict_and_none():
    """AC1: extract_text_content normalizes AIMessage, str, list blocks (excluding thinking), dict, and None."""
    assert extract_text_content("  hello world  ") == "  hello world  "
    assert extract_text_content(None) == ""
    assert extract_text_content({"type": "text", "text": "from dict"}) == "from dict"

    msg_blocks = AIMessage(
        content=[
            {"type": "thinking", "thinking": "internal chain of thought"},
            {"type": "text", "text": "greet"},
            {"type": "text", "text": "ing"},
        ]
    )
    assert extract_text_content(msg_blocks).strip() == "greeting"

    assert extract_text_content(["part1 ", "part2"]) == "part1 part2"
    assert extract_text_content(AIMessage(content="plain")) == "plain"


def test_generic_query_handler_routes_and_greets_with_list_content():
    """AC2: QueryHandler._route_query and _process_greeting_query handle Gemini list content blocks."""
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
    assert route == "greeting"

    greeting_res = qh._process_greeting_query("hi", "u1", "s1", "r1")
    assert greeting_res.answer == "Hello! How can I help?"


def test_handler_tools_handle_list_content_blocks():
    """AC3: All handler tools normalize list-structured AIMessage.content into plain strings."""
    from handler.tools.hypothetical_answer import HypotheticalAnswerGenerator
    from handler.tools.query_expander import QueryExpander
    from handler.tools.response_critic import ResponseCritic
    from handler.tools.response_formatter import ResponseFormatter
    from handler.tools.suggested_questions_generator import SuggestedQuestionsGenerator

    mock_llm = MagicMock()
    mock_cfg = MagicMock()
    mock_cfg.get_model.return_value = mock_llm

    # ResponseFormatter
    mock_llm.invoke.return_value = AIMessage(content=[{"type": "text", "text": "markdown\n"}])
    fmt = ResponseFormatter(llm=mock_llm, config=mock_cfg)
    assert fmt._detect_output_format("How to deploy?") == "markdown"

    # QueryExpander
    mock_llm.invoke.return_value = AIMessage(content=[{"type": "text", "text": "expanded query 1\nexpanded query 2"}])
    qe = QueryExpander(llm=mock_llm, config=mock_cfg)
    qe.logger = MagicMock()
    expanded = qe.run("deploy")
    assert expanded == ["expanded query 1", "expanded query 2"]

    # HypotheticalAnswerGenerator
    mock_llm.invoke.return_value = AIMessage(content=[{"type": "text", "text": "Hypothetical answer."}])
    ha = HypotheticalAnswerGenerator(config=mock_cfg)
    ha.logger = MagicMock()
    assert ha.run("deploy") == "Hypothetical answer."

    # ResponseCritic
    mock_llm.invoke.return_value = AIMessage(content=[{"type": "text", "text": "- Improve clarity"}])
    rc = ResponseCritic.__new__(ResponseCritic)
    rc.llm = mock_llm
    rc.logger = MagicMock()
    assert rc._enhance_response("q", "orig", {"documents": [SimpleNamespace(content="doc", metadata={})]}, ["- Improve clarity"]) == "- Improve clarity"

    # SuggestedQuestionsGenerator
    mock_llm.invoke.return_value = AIMessage(content=[{"type": "text", "text": "1. Follow up?"}])
    sq = SuggestedQuestionsGenerator.__new__(SuggestedQuestionsGenerator)
    sq.enabled = True
    sq.llm = mock_llm
    sq.logger = MagicMock()
    sq.max_questions = 3
    sq.prompt_template = "{original_query} {answer_content} {sources} {chat_history}"
    ctx = SimpleNamespace(original_query="q", answer_content="ans", sources=[], chat_history=None)
    assert isinstance(sq.run(ctx), list)

"""LangGraph StateGraph RAG agent replacing legacy ReActAgent."""

from __future__ import annotations

import asyncio
import inspect
import os
from typing import Annotated, Any, Dict, List, Optional, TypedDict

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from config.common_settings import CommonConfig
from handler.tools.citation_extractor import CitationContext, CitationExtractor
from handler.tools.document_retriever import DocumentRetriever
from handler.tools.suggested_questions_generator import QuestionContext, SuggestedQuestionsGenerator
from observability.otel_tracer import RAGTracer
from utils.logging_util import logger


class RAGState(TypedDict, total=False):
    messages: Annotated[List[AnyMessage], add_messages]
    query: str
    user_id: str
    session_id: str
    request_id: str
    strict_grounding: bool
    documents: List[Dict[str, Any]]
    answer: str
    citations: List[Dict[str, Any]]
    suggested_questions: List[str]
    confidence: float
    refusal: Optional[Dict[str, Any]]
    trace_summary: Dict[str, Any]
    usage: Dict[str, Any]


def build_checkpointer() -> Any:
    """Return PostgresSaver when POSTGRES_URI & driver are configured, else InMemorySaver."""
    pg_uri = os.getenv("POSTGRES_URI")
    if pg_uri:
        try:
            from langgraph.checkpoint.postgres import PostgresSaver  # type: ignore

            return PostgresSaver.from_conn_string(pg_uri)
        except Exception as exc:
            logger.debug(f"PostgresSaver unavailable, using InMemorySaver: {exc}")
    return InMemorySaver()


def _serialize_doc(doc: Document) -> Dict[str, Any]:
    return {
        "page_content": getattr(doc, "page_content", ""),
        "metadata": dict(getattr(doc, "metadata", {}) or {}),
    }


def _deserialize_doc(item: Dict[str, Any]) -> Document:
    return Document(
        page_content=item.get("page_content", ""),
        metadata=dict(item.get("metadata") or {}),
    )


class LangGraphRAGAgent:
    """LangGraph StateGraph pipeline: retrieve -> generate -> postprocess."""

    def __init__(
        self,
        llm: BaseChatModel,
        config: CommonConfig,
        retriever: Optional[DocumentRetriever] = None,
        checkpointer: Optional[Any] = None,
    ):
        self.llm = llm
        self.config = config
        self.logger = logger
        self.retriever = retriever or DocumentRetriever(config)
        self.citation_extractor = CitationExtractor(config)
        self.question_generator = SuggestedQuestionsGenerator(llm, config)
        self.tracer = RAGTracer.from_config(config)
        self.checkpointer = checkpointer or build_checkpointer()
        self.graph = self._compile_graph()

    def _compile_graph(self):
        builder = StateGraph(RAGState)
        builder.add_node("retrieve", self._node_retrieve)
        builder.add_node("generate", self._node_generate)
        builder.add_node("postprocess", self._node_postprocess)

        builder.add_edge(START, "retrieve")
        builder.add_edge("retrieve", "generate")
        builder.add_edge("generate", "postprocess")
        builder.add_edge("postprocess", END)
        return builder.compile(checkpointer=self.checkpointer)

    async def _node_retrieve(self, state: RAGState) -> Dict[str, Any]:
        query = state["query"]
        with self.tracer.trace_span("langgraph.retrieve", {"rag.query.length": len(query)}):
            docs = await asyncio.to_thread(self.retriever.run, query=query)
        serialized = [_serialize_doc(d) for d in (docs or [])]
        return {"documents": serialized}

    async def _node_generate(self, state: RAGState) -> Dict[str, Any]:
        docs = state.get("documents") or []
        strict = bool(state.get("strict_grounding", False))

        if strict and not docs:
            refusal = {
                "code": "INSUFFICIENT_EVIDENCE",
                "reason": "Insufficient verified evidence in knowledge base sources.",
            }
            answer = (
                "I do not have enough verified evidence in the knowledge base "
                "to answer this question accurately."
            )
            return {
                "answer": answer,
                "refusal": refusal,
                "confidence": 0.0,
                "usage": {"output_tokens": 0},
                "messages": [AIMessage(content=answer)],
            }

        context_lines = []
        for idx, doc in enumerate(docs, start=1):
            meta = doc.get("metadata") or {}
            source = meta.get("source", "unknown")
            heading = meta.get("heading_path", "")
            prefix = f"[{idx}] ({source}" + (f" | {heading}" if heading else "") + ")"
            context_lines.append(f"{prefix}\n{doc.get('page_content', '')}")

        context_block = "\n\n".join(context_lines) if context_lines else "No context found."
        system_prompt = (
            "You are a helpful enterprise RAG assistant. Answer accurately using the provided context. "
            "Cite sources with [1], [2] markers when supported by the context.\n\n"
            f"Context:\n{context_block}"
        )

        # Window recent conversation turns from checkpointed state
        prior_messages = list(state.get("messages") or [])[-10:]
        prompt_messages = [SystemMessage(content=system_prompt)] + prior_messages

        with self.tracer.trace_span("langgraph.generate", {"rag.docs.count": len(docs)}):
            if hasattr(self.llm, "ainvoke"):
                maybe_coro = self.llm.ainvoke(prompt_messages)
                if inspect.isawaitable(maybe_coro):
                    ai_msg = await maybe_coro
                else:
                    ai_msg = await asyncio.to_thread(self.llm.invoke, prompt_messages)
            else:
                ai_msg = await asyncio.to_thread(self.llm.invoke, prompt_messages)

        answer = getattr(ai_msg, "content", str(ai_msg))
        usage = {
            "output_tokens": len(answer.split()) if answer else 0,
        }
        return {
            "answer": answer,
            "refusal": None,
            "usage": usage,
            "messages": [AIMessage(content=answer)],
        }

    async def _node_postprocess(self, state: RAGState) -> Dict[str, Any]:
        docs = [_deserialize_doc(d) for d in (state.get("documents") or [])]
        citations: List[Dict[str, Any]] = []
        if docs and self.citation_extractor:
            try:
                citations = self.citation_extractor.run(
                    CitationContext(documents=docs, web_results=[])
                )
            except Exception as exc:
                self.logger.debug(f"Citation extraction fallback: {exc}")

        if not citations and docs:
            citations = [
                {
                    "marker": idx,
                    "doc_id": d.metadata.get("doc_id") or d.metadata.get("trunk_id") or f"doc-{idx}",
                    "title": d.metadata.get("source", "Document"),
                    "heading_path": d.metadata.get("heading_path", ""),
                    "page_no": d.metadata.get("page_no"),
                    "snippet": d.page_content[:240],
                    "score": float(d.metadata.get("relevance_score", d.metadata.get("vector_score", 0.0))),
                }
                for idx, d in enumerate(docs, start=1)
            ]

        if state.get("refusal") is not None:
            confidence = 0.0
        elif docs:
            top_score = max(
                float(d.metadata.get("relevance_score", d.metadata.get("vector_score", 0.75)))
                for d in docs
            )
            confidence = round(min(max(top_score, 0.0), 1.0), 3)
        else:
            confidence = 0.35

        suggested_questions: List[str] = []
        if (
            state.get("refusal") is None
            and self.question_generator
            and getattr(self.question_generator, "is_enabled", False)
        ):
            try:
                suggested_questions = self.question_generator.run(
                    QuestionContext(
                        original_query=state["query"],
                        answer_content=state.get("answer", ""),
                        sources=citations,
                        metadata={},
                    )
                )
            except Exception as exc:
                self.logger.debug(f"SuggestedQuestionsGenerator skipped: {exc}")

        trace_summary = {
            "engine": "langgraph",
            "nodes": ["retrieve", "generate", "postprocess"],
            "doc_count": len(docs),
            "request_id": state.get("request_id", ""),
        }
        return {
            "citations": citations,
            "suggested_questions": suggested_questions,
            "confidence": confidence,
            "trace_summary": trace_summary,
        }

    async def process_query(
        self,
        user_input: str,
        user_id: str = "",
        session_id: str = "",
        request_id: str = "",
        strict_grounding: Optional[bool] = None,
    ) -> Dict[str, Any]:
        if strict_grounding is None:
            strict_grounding = bool(
                self.config.get_query_config("features.strict_grounding", False)
            )
        config = {"configurable": {"thread_id": session_id or request_id or "default"}}
        initial_state: RAGState = {
            "messages": [HumanMessage(content=user_input)],
            "query": user_input,
            "user_id": user_id,
            "session_id": session_id,
            "request_id": request_id,
            "strict_grounding": strict_grounding,
        }
        final_state = await self.graph.ainvoke(initial_state, config=config)
        return {
            "answer": final_state.get("answer", ""),
            "citations": final_state.get("citations", []),
            "suggested_questions": final_state.get("suggested_questions", []),
            "confidence": final_state.get("confidence", 0.0),
            "refusal": final_state.get("refusal"),
            "trace_summary": final_state.get("trace_summary", {}),
            "usage": final_state.get("usage", {}),
            "metadata": {
                "status": "completed",
                "engine": "langgraph",
                "confidence": final_state.get("confidence", 0.0),
                "refusal": final_state.get("refusal"),
                "trace_summary": final_state.get("trace_summary", {}),
                "usage": final_state.get("usage", {}),
            },
        }

    def astream_events(
        self,
        user_input: str,
        user_id: str = "",
        session_id: str = "",
        request_id: str = "",
        strict_grounding: Optional[bool] = None,
    ):
        if strict_grounding is None:
            strict_grounding = bool(
                self.config.get_query_config("features.strict_grounding", False)
            )
        config = {"configurable": {"thread_id": session_id or request_id or "default"}}
        initial_state: RAGState = {
            "messages": [HumanMessage(content=user_input)],
            "query": user_input,
            "user_id": user_id,
            "session_id": session_id,
            "request_id": request_id,
            "strict_grounding": strict_grounding,
        }
        return self.graph.astream_events(initial_state, config=config, version="v2")

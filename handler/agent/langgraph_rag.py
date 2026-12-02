"""LangGraph StateGraph RAG agent with Adaptive-RAG routing, zero-LLM CRAG, and bounded multi-hop."""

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
from handler.agent.adaptive_router import classify_query_route, evaluate_retrieval_crag
from handler.tools.citation_extractor import CitationContext, CitationExtractor
from handler.tools.document_retriever import DocumentRetriever
from handler.tools.suggested_questions_generator import QuestionContext, SuggestedQuestionsGenerator
from observability.otel_tracer import RAGTracer
from utils.logging_util import logger


class RAGState(TypedDict, total=False):
    messages: Annotated[List[AnyMessage], add_messages]
    query: str
    active_query: str
    user_id: str
    session_id: str
    request_id: str
    strict_grounding: bool
    user_context: Optional[Dict[str, Any]]
    route: str
    hop_count: int
    max_hops: int
    crag_verdict: str
    documents: List[Dict[str, Any]]
    answer: str
    citations: List[Dict[str, Any]]
    suggested_questions: List[str]
    confidence: float
    refusal: Optional[Dict[str, Any]]
    trace_summary: Dict[str, Any]
    usage: Dict[str, Any]


def build_checkpointer() -> tuple[Any, Optional[Any]]:
    """Return (checkpointer, pool) using AsyncPostgresSaver when configured, else (InMemorySaver, None)."""
    pg_uri = os.getenv("POSTGRES_URI")
    if pg_uri:
        try:
            from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver  # type: ignore
            from psycopg_pool import AsyncConnectionPool  # type: ignore

            pool = AsyncConnectionPool(
                conninfo=pg_uri,
                max_size=20,
                kwargs={"autocommit": True},
                open=False,
            )
            return AsyncPostgresSaver(pool), pool
        except Exception as exc:
            logger.debug(f"AsyncPostgresSaver unavailable, using InMemorySaver: {exc}")
    return InMemorySaver(), None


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
    """LangGraph StateGraph pipeline: route -> retrieve -> crag_eval -> (refine) -> generate -> postprocess."""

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
        if checkpointer is not None:
            self.checkpointer = checkpointer
            self._pg_pool = None
        else:
            self.checkpointer, self._pg_pool = build_checkpointer()
        self._checkpointer_ready = False
        self._setup_lock = asyncio.Lock()
        self.graph = self._compile_graph()

    async def _ensure_checkpointer_ready(self) -> None:
        if self._checkpointer_ready:
            return
        async with self._setup_lock:
            if self._checkpointer_ready:
                return
            if self._pg_pool is not None and hasattr(self._pg_pool, "open"):
                await self._pg_pool.open()
            if hasattr(self.checkpointer, "setup"):
                maybe_coro = self.checkpointer.setup()
                if inspect.isawaitable(maybe_coro):
                    await maybe_coro
            self._checkpointer_ready = True

    async def aclose(self) -> None:
        """Close the underlying async Postgres pool if initialized."""
        if self._pg_pool is not None and hasattr(self._pg_pool, "close"):
            await self._pg_pool.close()

    def _compile_graph(self):
        builder = StateGraph(RAGState)
        builder.add_node("route", self._node_route)
        builder.add_node("retrieve", self._node_retrieve)
        builder.add_node("crag_eval", self._node_crag_eval)
        builder.add_node("refine", self._node_refine)
        builder.add_node("generate", self._node_generate)
        builder.add_node("postprocess", self._node_postprocess)

        builder.add_edge(START, "route")
        builder.add_conditional_edges(
            "route",
            lambda s: "generate" if s.get("route") == "direct" else "retrieve",
            {"generate": "generate", "retrieve": "retrieve"},
        )
        builder.add_edge("retrieve", "crag_eval")
        builder.add_conditional_edges(
            "crag_eval",
            self._route_after_crag,
            {"refine": "refine", "generate": "generate"},
        )
        builder.add_edge("refine", "retrieve")
        builder.add_edge("generate", "postprocess")
        builder.add_edge("postprocess", END)
        return builder.compile(checkpointer=self.checkpointer)

    @staticmethod
    def _route_after_crag(state: RAGState) -> str:
        verdict = state.get("crag_verdict", "correct")
        hop_count = int(state.get("hop_count", 0))
        max_hops = min(int(state.get("max_hops", 4)), 4)
        if verdict != "correct" and state.get("route") == "agentic" and hop_count < max_hops:
            return "refine"
        return "generate"

    async def _node_route(self, state: RAGState) -> Dict[str, Any]:
        override = None
        if self.config is not None and hasattr(self.config, "get_query_config"):
            raw = self.config.get_query_config("routing.mode", None)
            if isinstance(raw, str):
                override = raw
        route = classify_query_route(state["query"], override_mode=override)
        return {
            "route": route,
            "active_query": state["query"],
            "hop_count": 0,
            "max_hops": min(int(state.get("max_hops", 4)), 4),
            "documents": [] if route == "direct" else state.get("documents", []),
        }

    async def _node_retrieve(self, state: RAGState) -> Dict[str, Any]:
        query = state.get("active_query") or state["query"]
        user_context = state.get("user_context")
        with self.tracer.trace_span("langgraph.retrieve", {"rag.query.length": len(query)}):
            kwargs: Dict[str, Any] = {"query": query}
            if user_context is not None:
                kwargs["user_context"] = user_context
            docs = await asyncio.to_thread(self.retriever.run, **kwargs)

        existing = list(state.get("documents") or []) if state.get("hop_count", 0) > 0 else []
        serialized = existing + [_serialize_doc(d) for d in (docs or [])]
        return {"documents": serialized}

    async def _node_crag_eval(self, state: RAGState) -> Dict[str, Any]:
        docs = state.get("documents") or []
        verdict = evaluate_retrieval_crag(docs)
        return {"crag_verdict": verdict}

    async def _node_refine(self, state: RAGState) -> Dict[str, Any]:
        next_hop = int(state.get("hop_count", 0)) + 1
        query = state["query"]
        suffixes = ("details", "related concepts", "supporting evidence", "summary")
        suffix = suffixes[min(next_hop - 1, len(suffixes) - 1)]
        existing = list(state.get("documents") or [])
        seen = {
            (d.get("metadata", {}).get("doc_id") or "", d.get("page_content", "")[:80])
            for d in existing
        }
        if hasattr(self.retriever, "search_graph"):
            user_context = state.get("user_context")
            try:
                graph_docs = await asyncio.to_thread(
                    self.retriever.search_graph, query, user_context=user_context
                )
            except TypeError:
                graph_docs = await asyncio.to_thread(self.retriever.search_graph, query)
            for d in graph_docs or []:
                ser = _serialize_doc(d)
                key = (ser.get("metadata", {}).get("doc_id") or "", ser.get("page_content", "")[:80])
                if key not in seen:
                    seen.add(key)
                    existing.append(ser)
        return {
            "hop_count": next_hop,
            "active_query": f"{query} {suffix}",
            "documents": existing,
        }

    async def _node_generate(self, state: RAGState) -> Dict[str, Any]:
        docs = state.get("documents") or []
        strict = bool(state.get("strict_grounding", False))
        route = state.get("route", "fast")

        if route != "direct" and strict and (not docs or state.get("crag_verdict") == "incorrect"):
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

        route = state.get("route", "fast")
        hop_count = int(state.get("hop_count", 0))
        if route == "direct":
            nodes = ["route", "generate", "postprocess"]
        elif hop_count > 0:
            nodes = ["route", "retrieve", "crag_eval", "refine", "generate", "postprocess"]
        else:
            nodes = ["route", "retrieve", "crag_eval", "generate", "postprocess"]
        trace_summary = {
            "engine": "langgraph",
            "route": route,
            "hop_count": int(state.get("hop_count", 0)),
            "crag_verdict": state.get("crag_verdict", "skipped" if route == "direct" else "correct"),
            "nodes": nodes,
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
        user_context: Optional[Dict[str, Any]] = None,
        max_hops: int = 4,
    ) -> Dict[str, Any]:
        await self._ensure_checkpointer_ready()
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
            "user_context": user_context,
            "max_hops": min(max_hops, 4),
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

    async def astream_events(
        self,
        user_input: str,
        user_id: str = "",
        session_id: str = "",
        request_id: str = "",
        strict_grounding: Optional[bool] = None,
        user_context: Optional[Dict[str, Any]] = None,
        max_hops: int = 4,
    ):
        await self._ensure_checkpointer_ready()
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
            "user_context": user_context,
            "max_hops": min(max_hops, 4),
        }
        async for event in self.graph.astream_events(initial_state, config=config, version="v2"):
            yield event

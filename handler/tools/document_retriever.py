import concurrent.futures
import re
import threading
import traceback
from typing import Any, Dict, List, Optional

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from config.common_settings import CommonConfig
from handler.store.graph_store_helper import GraphStoreHelper
from handler.tools.base_tool import BaseTool, ToolDescription, ToolCategory, ToolArgument
from handler.tools.hypothetical_answer import HypotheticalAnswerGenerator
from handler.tools.query_expander import QueryExpander
from utils.logging_util import logger

_RETRIEVER_EXECUTOR = concurrent.futures.ThreadPoolExecutor(max_workers=4)
_HYBRID_ENCODER_LOCK = threading.Lock()
_HYBRID_ENCODER_CACHE: Dict[str, Any] = {}


def build_qdrant_acl_filter(user_context: Optional[Dict[str, Any]] = None):
    """Build Qdrant pre-filter enforcing status=='INDEXED' and fail-closed ACL/tier/sensitivity.

    Always filters out unindexed/quarantined docs even when `user_context` is None.
    When `acl_groups` is present (even empty), restricts matches strictly via `MatchAny`.
    """
    from qdrant_client.http.models import FieldCondition, Filter, MatchAny, MatchValue

    must_conditions = [
        FieldCondition(key="metadata.status", match=MatchValue(value="INDEXED"))
    ]
    ctx = user_context or {}
    if "acl_groups" in ctx and ctx["acl_groups"] is not None:
        groups = [str(g) for g in ctx["acl_groups"] if str(g).strip()]
        must_conditions.append(
            FieldCondition(key="metadata.acl_groups", match=MatchAny(any=groups))
        )
    if ctx.get("tenant_id"):
        must_conditions.append(
            FieldCondition(key="metadata.tenant_id", match=MatchValue(value=str(ctx["tenant_id"])))
        )
    sensitivities = ctx.get("allowed_sensitivities")
    if sensitivities:
        must_conditions.append(
            FieldCondition(key="metadata.sensitivity", match=MatchAny(any=list(sensitivities)))
        )
    allowed_tiers = ctx.get("allowed_tiers")
    if allowed_tiers:
        must_conditions.append(
            FieldCondition(key="metadata.tier", match=MatchAny(any=list(allowed_tiers)))
        )
    return Filter(must=must_conditions)


class DocumentRetriever(BaseTool):
    def __init__(self, config: CommonConfig, lightrag_pilot: Optional[Any] = None):
        super().__init__(config)
        self.llm = self.config.get_model("chatllm")
        self.vectorstore = self.config.get_vector_store()
        self.config = config
        self.logger = logger
        self.lightrag_pilot = lightrag_pilot
        self.query_expander = QueryExpander(self.llm, config)
        self.hypothetical_generator = HypotheticalAnswerGenerator(config)
        self.nlp = self.config.get_nlp_spacy()

        if self.config.get_query_config("search.graph_search_enabled", False):
            self.graph_store = self.config.get_graph_store()
            self.graph_store_helper = GraphStoreHelper(self.graph_store, config)

        # Configure reranking weights based on reranker type
        self.rerank_enabled = config.get_query_config("search.rerank_enabled", False)
        self.reranker = config.get_model("rerank") if self.rerank_enabled else None

        # Set weights based on reranker type
        if self.rerank_enabled and self.reranker:
            # Check if using a strong reranker (unwrap RerankerAdapter and check module/qualname/config)
            backend = getattr(self.reranker, "backend", self.reranker)
            backend_desc = (
                f"{backend.__class__.__module__}.{backend.__class__.__qualname__} "
                f"{getattr(backend, 'model_name_or_path', getattr(backend, 'model_name', ''))}"
            ).lower()
            raw_cfg = getattr(config, "config", None)
            configured_rerank_type = (
                str(raw_cfg.get("app", {}).get("models", {}).get("rerank", {}).get("type", "") or "").lower()
                if isinstance(raw_cfg, dict)
                else ""
            )
            is_strong_reranker = configured_rerank_type in ("bge", "qwen3", "jina") or any(
                name in backend_desc for name in ("flagembedding", "bge", "qwen3", "e5", "bert", "jina")
            )

            # Default weights for strong rerankers (0.7 rerank, 0.3 vector)
            default_rerank_weight = 0.7 if is_strong_reranker else 0.5
            default_vector_weight = 1.0 - default_rerank_weight
        else:
            # For BM25 reranking
            default_rerank_weight = 0.5
            default_vector_weight = 0.5

        # Allow override through config
        self.rerank_weight = config.get_query_config("search.rerank_weight", default_rerank_weight)
        self.vector_weight = config.get_query_config("search.vector_weight", default_vector_weight)

        # Validate weights
        if abs(self.vector_weight + self.rerank_weight - 1.0) > 1e-6:
            self.logger.warning(
                f"Reranking weights should sum to 1.0. Current sum: {self.vector_weight + self.rerank_weight}. "
                f"Using reranker: {self.reranker.__class__.__name__ if self.reranker else 'BM25'}"
            )

        self.max_documents = config.get_query_config("search.top_k", 5)
        self.relevance_threshold = config.get_query_config("search.relevance_threshold", 0.6)
        self._executor = _RETRIEVER_EXECUTOR

    @property
    def description(self) -> ToolDescription:
        return ToolDescription(
            name="document_retriever",
            description="Retrieves relevant documents from the vector database or graph database",
            category=ToolCategory.RETRIEVAL,
            args={
                "query": ToolArgument(
                    description="The search query",
                    type="str",
                    example="What is the capital of France?",
                    optional=False
                ),
                # "relevance_threshold": ToolArgument(
                #     description="Relevance threshold score",
                #     type="float",
                #     example="0.6",
                #     optional=True
                # ),
                # "max_documents": ToolArgument(
                #     description="Maximum number of documents can be returned",
                # )
            },
            return_type="List[Document]"
        )

    def run(self, query: str = None, relevance_threshold: float = None, max_documents: int = None, **kwargs) -> List[Document]:
        if query is not None and "query" not in kwargs:
            kwargs["query"] = query
        self.validate_inputs(**kwargs)

        try:
            from observability.otel_tracer import RAGTracer

            tracer = RAGTracer.from_config(self.config)
            query = kwargs["query"]
            max_documents = (
                max_documents
                if max_documents is not None
                else kwargs.get("max_documents", self.config.get_query_config("search.top_k", self.max_documents))
            )
            relevance_threshold = (
                relevance_threshold
                if relevance_threshold is not None
                else kwargs.get("relevance_threshold", self.config.get_query_config("search.relevance_threshold", self.relevance_threshold))
            )

            user_context = kwargs.get("user_context")
            with tracer.trace_span(
                "retrieve",
                {
                    "rag.query.length": len(query),
                    "rag.retrieval.max_k": max_documents,
                    "langfuse.observation.input": query,
                    "rag.retrieval.acl_groups": list((user_context or {}).get("acl_groups") or []),
                },
            ) as retrieve_span:
                # 1. Query Expansion (respects search.query_expansion_enabled in config)
                if self.config.get_query_config("search.query_expansion_enabled", True):
                    expanded_queries = self.query_expander.expand_query(query)
                    self.logger.info(f"Expanded queries: {expanded_queries}")
                else:
                    expanded_queries = []
                all_queries = [query] + (expanded_queries or [])

                self.logger.info(f"Retrieving documents for query: {query}")

                # 2. Vector Search with all queries in parallel using shared executor
                vector_results = []

                def _dense_fallback(q: str):
                    qdrant_filter = build_qdrant_acl_filter(user_context)
                    try:
                        results = self.vectorstore.similarity_search_with_score(
                            query=q,
                            k=max_documents,
                            filter=qdrant_filter,
                        )
                    except TypeError:
                        # Fail-closed: only allow filter-less call when store is a simple test fake without ACL enforcement
                        if user_context is not None:
                            self.logger.error(
                                "Vector store rejected ACL filter kwarg; failing closed to prevent unauthorized retrieval."
                            )
                            return []
                        results = self.vectorstore.similarity_search_with_score(
                            query=q,
                            k=max_documents,
                        )
                    docs = []
                    for doc, score in results:
                        doc.metadata["vector_score"] = score
                        docs.append(doc)
                    return docs

                def _search_single(q: str):
                    # Try Qdrant native dense+sparse hybrid search (RRF) first; if the optional
                    # FlagEmbedding encoder fails to import/load, degrade cleanly to ACL-filtered
                    # dense search rather than crashing the request.
                    if (
                        self.config.get_query_config("search.hybrid_enabled", False)
                        and hasattr(self.vectorstore, "client")
                        and hasattr(self.vectorstore, "collection_name")
                    ):
                        try:
                            return self._hybrid_qdrant_search(q, max_documents, user_context=user_context)
                        except Exception as hybrid_exc:
                            self.logger.warning(
                                f"Hybrid Qdrant search unavailable ({type(hybrid_exc).__name__}: {hybrid_exc}); "
                                "falling back to ACL-filtered dense search."
                            )
                            return _dense_fallback(q)
                    return _dense_fallback(q)

                for docs in self._executor.map(_search_single, all_queries):
                    vector_results.extend(docs)

                # 3. Graph Database Search (if enabled)
                if self.config.get_query_config("search.graph_search_enabled", False):
                    try:
                        graph_results = self.graph_store_helper.find_related_chunks(
                            query, max_documents, user_context=user_context
                        )
                    except TypeError:
                        graph_results = (
                            []
                            if user_context is not None
                            else self.graph_store_helper.find_related_chunks(query, max_documents)
                        )
                    self.logger.debug(f"Graph search results: {graph_results}")
                    vector_results.extend(graph_results)

                # 4. Hypothetical Answer Search (if enabled and generator available)
                hyp_gen = getattr(self, "hypothetical_generator", None)
                if hyp_gen and self.config.get_query_config("search.hypothetical_answer_enabled", False):
                    hypothetical = hyp_gen.generate(query)
                    self.logger.debug(f"Hypothetical answer: {hypothetical}")
                    if hypothetical:
                        hyp_filter = build_qdrant_acl_filter(user_context)
                        try:
                            hyp_results = self.vectorstore.similarity_search_with_score(
                                query=hypothetical,
                                k=max_documents,
                                filter=hyp_filter,
                            )
                        except TypeError:
                            hyp_results = (
                                []
                                if user_context is not None
                                else self.vectorstore.similarity_search_with_score(
                                    query=hypothetical,
                                    k=max_documents,
                                )
                            )
                        for doc, score in hyp_results:
                            doc.metadata["vector_score"] = score
                            vector_results.append(doc)

                # 5. Merge and deduplicate results
                merged_results = self._deduplicate_results(vector_results)

                # 6. Rerank using appropriate method
                with tracer.trace_span(
                    "rerank",
                    {
                        "rag.rerank.enabled": self.rerank_enabled,
                        "rag.rerank.candidates": len(merged_results),
                        "langfuse.observation.input": {"query": query, "candidate_count": len(merged_results)},
                    },
                ) as rerank_span:
                    reranked_results = self._rerank_documents(query, merged_results)
                    top_score = max(
                        (float(d.metadata.get("relevance_score", 0.0) or 0.0) for d in reranked_results),
                        default=0.0,
                    )
                    rerank_span.set_attribute("rag.rerank.top_score", round(top_score, 4))
                    rerank_span.set_attribute("langfuse.observation.output", {"top_score": round(top_score, 4), "threshold": relevance_threshold})

                # 7. Filter and return top results using unified relevance_score semantics
                final_results = [
                    doc for doc in reranked_results
                    if doc.metadata.get("relevance_score", 0.0) >= relevance_threshold
                ][:max_documents]

                doc_ids = [
                    str(doc.metadata.get("doc_id") or doc.metadata.get("trunk_id") or doc.metadata.get("source") or "")
                    for doc in final_results
                ]
                retrieve_span.set_attribute("rag.retrieval.doc_ids", [d for d in doc_ids if d])
                retrieve_span.set_attribute("rag.retrieval.count", len(final_results))
                retrieve_span.set_attribute(
                    "langfuse.observation.output",
                    {"count": len(final_results), "doc_ids": [d for d in doc_ids if d][:10]},
                )

            self.logger.info(
                f"Retrieved {len(final_results)} relevant documents "
                f"(threshold: {relevance_threshold}, reranking: {self.rerank_enabled})"
            )

            return final_results

        except Exception as e:
            self.logger.error(f"Error retrieving documents: {str(e)}, stack: {traceback.format_exc()}")
            return []

    def _rerank_documents(self, query: str, documents: List[Document]) -> List[Document]:
        """Rerank documents using model-based reranker or BM25"""
        try:
            if self.rerank_enabled and self.reranker:
                self.logger.debug("Using model-based reranker")
                return self._model_rerank(query, documents)
            else:
                self.logger.debug("Using BM25 reranker")
                return self._bm25_rerank(query, documents)
        except Exception as e:
            self.logger.error(f"Error during reranking: {str(e)}, stack: {traceback.format_exc()}")
            return documents

    def _model_rerank(self, query: str, documents: List[Document]) -> List[Document]:
        """Rerank documents using the configured reranker model"""
        try:
            # Use plain text for reranking if available
            passages = [
                doc.metadata.get("plain_text", doc.page_content)
                for doc in documents
            ]

            from handler.tools.reranker_adapter import RerankerAdapter

            adapter = (
                self.reranker
                if isinstance(self.reranker, RerankerAdapter)
                else RerankerAdapter(self.reranker)
            )
            rerank_scores = adapter.compute_score(query, passages)

            # Update document metadata with optimized weights
            for doc, rerank_score in zip(documents, rerank_scores):
                vector_score = doc.metadata.get("vector_score", 0.0)
                doc.metadata.update({
                    "relevance_score": vector_score * self.vector_weight + rerank_score * self.rerank_weight,
                    "rerank_score": rerank_score,
                    "vector_score": vector_score
                })

            # Sort by combined score
            documents.sort(key=lambda x: x.metadata["relevance_score"], reverse=True)
            return documents

        except Exception as e:
            self.logger.error(f"Error during model reranking: {str(e)}")
            return documents

    def _get_hybrid_encoder(self):
        encoder = getattr(self, "hybrid_encoder", None)
        if encoder is not None:
            return encoder
        model_name = self.config.get_query_config("search.hybrid_model", "BAAI/bge-m3")
        with _HYBRID_ENCODER_LOCK:
            encoder = _HYBRID_ENCODER_CACHE.get(model_name)
            if encoder is not None:
                self.hybrid_encoder = encoder
                return encoder

            from FlagEmbedding import BGEM3FlagModel
            import zlib

            model = BGEM3FlagModel(model_name, use_fp16=True)

            class _BGEM3QueryEncoder:
                def encode_query(self, text: str) -> dict:
                    out = model.encode(
                        [text],
                        return_dense=True,
                        return_sparse=True,
                        return_colbert_vecs=False,
                    )
                    dense = out["dense_vecs"][0]
                    if hasattr(dense, "tolist"):
                        dense = dense.tolist()
                    indices, values = [], []
                    for tok, w in (out.get("lexical_weights", [{}])[0] or {}).items():
                        try:
                            idx = int(tok)
                        except (TypeError, ValueError):
                            idx = zlib.crc32(str(tok).encode("utf-8")) & 0x7FFFFFFF
                        if float(w) != 0.0:
                            indices.append(idx)
                            values.append(float(w))
                    return {
                        "dense": [float(v) for v in dense],
                        "sparse": {"indices": indices, "values": values},
                    }

            encoder = _BGEM3QueryEncoder()
            _HYBRID_ENCODER_CACHE[model_name] = encoder
            self.hybrid_encoder = encoder
        return encoder

    def search_graph(
        self,
        query: str,
        max_documents: int = 5,
        mode: str = "legacy",
        user_context: Optional[Dict[str, Any]] = None,
    ) -> List[Document]:
        """On-demand Neo4j / LightRAG dual-level graph retrieval for multi-hop queries.

        Note: mode="legacy" (default) preserves pre-existing unfiltered helper behavior;
        non-legacy modes ("local", "global", "dual") enforce unconditional status=="INDEXED"
        and fail-closed acl_groups filtering across all returned sources.
        """
        if mode not in {"legacy", "local", "global", "dual"}:
            raise ValueError(f"Unsupported search_graph mode: {mode!r}")

        helper = getattr(self, "graph_store_helper", None)
        helper_docs: List[Document] = []
        if helper is not None:
            try:
                docs = helper.find_related_chunks(query, max_documents)
                for doc in docs or []:
                    doc.metadata.setdefault("relevance_score", doc.metadata.get("vector_score", 0.75))
                helper_docs = docs or []
            except Exception as exc:
                self.logger.warning(f"On-demand graph search skipped: {exc}")
                helper_docs = []

        if mode == "legacy":
            return helper_docs

        from handler.tools.lightrag_pilot import filter_authorized_docs, rrf_fuse

        pilot = getattr(self, "lightrag_pilot", None)
        pilot_docs: List[Document] = []
        if pilot is not None:
            try:
                pilot_docs = pilot.retrieve(
                    query,
                    mode=mode,
                    top_k=max_documents,
                    user_context=user_context,
                )
            except Exception as exc:
                self.logger.warning(f"LightRAG pilot search skipped: {exc}")
                pilot_docs = []

        # Enforce unconditional fail-closed status + ACL filtering across ALL fused sources
        filtered_helper = filter_authorized_docs(helper_docs, user_context=user_context)
        filtered_pilot = filter_authorized_docs(pilot_docs, user_context=user_context)
        if not filtered_helper and not filtered_pilot:
            return []
        if not filtered_pilot:
            return filtered_helper[:max_documents]
        if not filtered_helper:
            return filtered_pilot[:max_documents]
        return rrf_fuse([filtered_helper, filtered_pilot], k_rrf=60, top_k=max_documents)

    def _hybrid_qdrant_search(
        self,
        query: str,
        k: int,
        user_context: Optional[Dict[str, Any]] = None,
    ) -> List[Document]:
        """Run Qdrant named dense + sparse Prefetch with native Fusion.RRF."""
        from qdrant_client.http.models import Fusion, FusionQuery, Prefetch, SparseVector

        encoder = self._get_hybrid_encoder()
        vec = encoder.encode_query(query)
        prefetch_limit = max(k * 2, 10)
        qdrant_filter = build_qdrant_acl_filter(user_context)
        query_kwargs: Dict[str, Any] = {
            "collection_name": self.vectorstore.collection_name,
            "prefetch": [
                Prefetch(query=vec["dense"], using="dense", limit=prefetch_limit, filter=qdrant_filter),
                Prefetch(
                    query=SparseVector(
                        indices=vec["sparse"]["indices"],
                        values=vec["sparse"]["values"],
                    ),
                    using="sparse",
                    limit=prefetch_limit,
                    filter=qdrant_filter,
                ),
            ],
            "query": FusionQuery(fusion=Fusion.RRF),
            "limit": k,
            "with_payload": True,
        }
        if qdrant_filter is not None:
            query_kwargs["query_filter"] = qdrant_filter
        res = self.vectorstore.client.query_points(**query_kwargs)
        points = getattr(res, "points", res) or []
        docs: List[Document] = []
        for point in points:
            payload = getattr(point, "payload", None) or {}
            metadata = dict(payload.get("metadata") or {})
            score = float(getattr(point, "score", 0.0) or 0.0)
            metadata["vector_score"] = score
            metadata.setdefault("relevance_score", score)
            docs.append(
                Document(
                    page_content=payload.get("page_content", ""),
                    metadata=metadata,
                )
            )
        return docs

    def _bm25_rerank(self, query: str, documents: List[Document]) -> List[Document]:
        """Rerank documents using BM25 algorithm"""
        try:
            # Tokenize documents and query
            tokenized_docs = [self._tokenize_text(doc.page_content) for doc in documents]
            tokenized_query = self._tokenize_text(query)

            if not tokenized_docs:
                return documents

            # Create BM25 model
            bm25 = BM25Okapi(tokenized_docs)

            # Get BM25 scores
            bm25_scores = bm25.get_scores(tokenized_query)

            # Normalize scores to 0-1 range
            if len(bm25_scores) > 0:
                min_score = min(bm25_scores)
                max_score = max(bm25_scores)
                if max_score > min_score:
                    normalized_scores = [(score - min_score) / (max_score - min_score)
                                         for score in bm25_scores]
                else:
                    normalized_scores = [1.0 for _ in bm25_scores]
            else:
                normalized_scores = []

            # Update document metadata with optimized weights
            for doc, bm25_score in zip(documents, normalized_scores):
                vector_score = doc.metadata.get("vector_score", 0.0)
                doc.metadata.update({
                    "relevance_score": vector_score * self.vector_weight + bm25_score * self.rerank_weight,
                    "rerank_score": bm25_score,
                    "vector_score": vector_score
                })

            # Sort by combined score
            documents.sort(key=lambda x: x.metadata["relevance_score"], reverse=True)
            return documents

        except Exception as e:
            self.logger.error(f"Error during BM25 reranking: {str(e)}")
            return documents

    def _tokenize_text(self, text: str) -> List[str]:
        """Simple tokenization"""
        try:
            if not text:
                return []

            # Process with spaCy
            doc = self.nlp(text)

            # Extract meaningful tokens while filtering out stop words and punctuation
            tokens = [
                token.lemma_.lower() for token in doc
                if not (token.is_stop or token.is_punct or token.is_space)
                   and len(token.text.strip()) > 1
            ]

            return tokens
        except Exception as e:
            self.logger.error(f"Error during tokenization: {str(e)}, stack:{traceback.format_exc()}")
            return self._fallback_tokenize_text(text)

    def _fallback_tokenize_text(self, text: str) -> List[str]:
        """
        Enhanced tokenization for BM25 with better text preprocessing
        """
        try:
            if not text:
                return []

            # Convert to lowercase
            text = text.lower()

            # Replace common contractions
            contractions = {
                "n't": " not",
                "'s": " is",
                "'m": " am",
                "'re": " are",
                "'ll": " will",
                "'ve": " have",
                "'d": " would"
            }
            for contraction, expansion in contractions.items():
                text = text.replace(contraction, expansion)

            # Remove special characters but keep important punctuation
            text = re.sub(r'[^a-z0-9\s\-\.]', ' ', text)

            # Replace multiple spaces with single space
            text = re.sub(r'\s+', ' ', text)

            # Split on whitespace
            tokens = text.split()

            # Remove very short tokens and common stop words (optional)
            stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to'}
            tokens = [
                token for token in tokens
                if len(token) > 1 and token not in stop_words
            ]

            # Handle numbers and special cases
            processed_tokens = []
            for token in tokens:
                # Keep numbers intact but remove standalone punctuation
                if token.replace('.', '').replace('-', '').isdigit():
                    processed_tokens.append(token)
                # Split hyphenated words
                elif '-' in token:
                    processed_tokens.extend(token.split('-'))
                else:
                    processed_tokens.append(token)

            return processed_tokens

        except Exception as e:
            self.logger.warning(f"Error in tokenization: {str(e)}")
            # Fallback to basic tokenization
            return text.lower().split()

    def _deduplicate_results(self, documents: List[Document]) -> List[Document]:
        """
        Deduplicate documents based on their IDs or content hash while preserving the highest scoring versions.
        """
        if not documents:
            return []

        unique_docs = {}
        
        for doc in documents:
            # Use document ID if available, otherwise fall back to content hash
            doc_id = getattr(doc, 'id', hash(doc.page_content))
            
            if doc_id in unique_docs:
                # Keep the version with the higher score
                existing_score = unique_docs[doc_id].metadata.get("vector_score", 0.0)
                current_score = doc.metadata.get("vector_score", 0.0)
                
                if current_score > existing_score:
                    unique_docs[doc_id] = doc
            else:
                unique_docs[doc_id] = doc

        # Convert back to list and sort by score
        deduplicated_docs = list(unique_docs.values())
        deduplicated_docs.sort(
            key=lambda x: x.metadata.get("vector_score", 0.0),
            reverse=True
        )
        
        self.logger.debug(
            f"Deduplication: {len(documents)} inputs -> {len(deduplicated_docs)} unique documents"
        )
        
        return deduplicated_docs

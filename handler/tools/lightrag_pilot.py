"""LightRAG-inspired dual-level (local entity + global theme) graph retrieval pilot."""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from langchain_core.documents import Document

_CAPITALIZED_SPAN_RE = re.compile(r"\b[A-Z][a-zA-Z0-9_-]*(?:\s+[A-Z0-9][a-zA-Z0-9_-]*)*\b")
_WORD_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> Set[str]:
    return set(_WORD_RE.findall((text or "").lower()))


def doc_dedup_key(doc: Document) -> str:
    """Stable deduplication key matching doc_id | source | sha256(page_content)."""
    meta = getattr(doc, "metadata", None) or {}
    if meta.get("doc_id"):
        return f"doc_id:{meta['doc_id']}"
    if meta.get("source"):
        return f"source:{meta['source']}"
    digest = hashlib.sha256((doc.page_content or "").encode("utf-8")).hexdigest()
    return f"sha256:{digest}"


def is_doc_authorized(doc: Document, user_context: Optional[Dict[str, Any]] = None) -> bool:
    """Unconditional fail-closed governance status and ACL group predicate.

    Intentionally stricter than build_qdrant_acl_filter:
    - Always requires metadata.get("status") == "INDEXED".
    - Always requires non-empty metadata.get("acl_groups").
    - When user_context is None/{} or has empty acl_groups, only "public" is admitted.
    """
    meta = getattr(doc, "metadata", None) or {}
    if meta.get("status") != "INDEXED":
        return False

    raw_acl = meta.get("acl_groups")
    if not isinstance(raw_acl, (list, tuple, set)) or len(raw_acl) == 0:
        return False
    doc_groups = {str(g) for g in raw_acl if g}
    if not doc_groups:
        return False

    if "public" in doc_groups:
        return True

    user_groups_raw = (user_context or {}).get("acl_groups") if isinstance(user_context, dict) else None
    if not isinstance(user_groups_raw, (list, tuple, set)) or len(user_groups_raw) == 0:
        return False
    user_groups = {str(g) for g in user_groups_raw if g}
    return bool(doc_groups & user_groups)


def filter_authorized_docs(
    docs: Iterable[Document],
    user_context: Optional[Dict[str, Any]] = None,
) -> List[Document]:
    """Filter documents through the unconditional fail-closed status + ACL gate."""
    return [doc for doc in docs if is_doc_authorized(doc, user_context)]


def rrf_fuse(
    ranked_lists: List[List[Document]],
    k_rrf: int = 60,
    top_k: int = 5,
    retrieval_level: Optional[str] = None,
) -> List[Document]:
    """Fuse ranked document lists using Reciprocal Rank Fusion (equal weights 1.0)."""
    if int(top_k) <= 0:
        return []
    scores: Dict[str, float] = defaultdict(float)
    best_docs: Dict[str, Document] = {}

    for docs in ranked_lists:
        seen_in_list: Set[str] = set()
        for rank, doc in enumerate(docs, start=1):
            key = doc_dedup_key(doc)
            if key in seen_in_list:
                continue
            seen_in_list.add(key)
            scores[key] += 1.0 / (k_rrf + rank)
            if key not in best_docs:
                best_docs[key] = doc

    ordered_keys = sorted(scores.keys(), key=lambda k: scores[k], reverse=True)[: int(top_k)]
    fused: List[Document] = []
    for key in ordered_keys:
        src = best_docs[key]
        meta = dict(src.metadata or {})
        meta["relevance_score"] = round(scores[key], 6)
        if retrieval_level is not None:
            meta["retrieval_level"] = retrieval_level
        fused.append(Document(page_content=src.page_content, metadata=meta))
    return fused


class LightRAGPilot:
    """Dual-level (local entity + global theme) in-memory graph retriever."""

    def __init__(self, k_rrf: int = 60):
        self.k_rrf = k_rrf
        self._docs: List[Document] = []
        self._entity_to_docs: Dict[str, List[int]] = defaultdict(list)
        self._entity_adj: Dict[str, Set[str]] = defaultdict(set)
        self._theme_to_docs: Dict[str, List[int]] = defaultdict(list)

    @classmethod
    def from_documents(
        cls,
        docs: List[Document],
        relations: Optional[List[Tuple[str, str, str]]] = None,
        k_rrf: int = 60,
    ) -> "LightRAGPilot":
        pilot = cls(k_rrf=k_rrf)
        pilot.index_documents(docs, relations=relations)
        return pilot

    @staticmethod
    def _extract_entities(doc: Document) -> List[str]:
        meta = doc.metadata or {}
        explicit = meta.get("entities") or []
        entities = [str(e).strip() for e in explicit if str(e).strip()]
        if not entities:
            spans = _CAPITALIZED_SPAN_RE.findall(doc.page_content or "")
            entities = [s.strip() for s in spans if len(s.strip()) > 2]
        # Preserve order without duplicates
        seen: Set[str] = set()
        unique: List[str] = []
        for ent in entities:
            norm = ent.lower()
            if norm not in seen:
                seen.add(norm)
                unique.append(norm)
        return unique

    def index_documents(
        self,
        docs: List[Document],
        relations: Optional[List[Tuple[str, str, str]]] = None,
    ) -> None:
        """Index documents, entities, co-occurrence or explicit relations, and global themes."""
        self._docs = list(docs or [])
        self._entity_to_docs.clear()
        self._entity_adj.clear()
        self._theme_to_docs.clear()

        for idx, doc in enumerate(self._docs):
            ents = self._extract_entities(doc)
            for ent in ents:
                self._entity_to_docs[ent].append(idx)

            # Deterministic co-occurrence edges when relations is None
            if relations is None and len(ents) > 1:
                for i, src in enumerate(ents):
                    for dst in ents[i + 1 :]:
                        self._entity_adj[src].add(dst)
                        self._entity_adj[dst].add(src)

            meta = doc.metadata or {}
            themes = meta.get("themes") or []
            for theme in themes:
                t_norm = str(theme).strip().lower()
                if t_norm:
                    self._theme_to_docs[t_norm].append(idx)

        if relations:
            for src, _rel, dst in relations:
                s_norm = str(src).strip().lower()
                d_norm = str(dst).strip().lower()
                if s_norm and d_norm:
                    self._entity_adj[s_norm].add(d_norm)
                    self._entity_adj[d_norm].add(s_norm)

    def _local_retrieve(self, query: str, user_context: Optional[Dict[str, Any]]) -> List[Document]:
        q_lower = (query or "").lower()
        q_tokens = _tokenize(query)
        seed_entities: Set[str] = set()
        for ent in self._entity_to_docs.keys():
            if ent in q_lower or (q_tokens and q_tokens & _tokenize(ent)):
                seed_entities.add(ent)

        # 1-hop + 2-hop entity neighborhood expansion
        hop_weights: Dict[str, float] = {}
        for ent in seed_entities:
            hop_weights[ent] = max(hop_weights.get(ent, 0.0), 1.0)
            for nbr in self._entity_adj.get(ent, set()):
                hop_weights[nbr] = max(hop_weights.get(nbr, 0.0), 0.7)
                for nbr2 in self._entity_adj.get(nbr, set()):
                    hop_weights[nbr2] = max(hop_weights.get(nbr2, 0.0), 0.45)

        doc_scores: Dict[int, float] = defaultdict(float)
        for ent, weight in hop_weights.items():
            for idx in self._entity_to_docs.get(ent, []):
                doc_scores[idx] += weight

        ranked_indices = sorted(doc_scores.keys(), key=lambda i: doc_scores[i], reverse=True)
        out: List[Document] = []
        for idx in ranked_indices:
            doc = self._docs[idx]
            if not is_doc_authorized(doc, user_context):
                continue
            meta = dict(doc.metadata or {})
            meta["retrieval_level"] = "local"
            meta["relevance_score"] = round(doc_scores[idx], 6)
            out.append(Document(page_content=doc.page_content, metadata=meta))
        return out

    def _global_retrieve(self, query: str, user_context: Optional[Dict[str, Any]]) -> List[Document]:
        q_tokens = _tokenize(query)
        doc_scores: Dict[int, float] = defaultdict(float)

        for theme, doc_indices in self._theme_to_docs.items():
            t_tokens = _tokenize(theme)
            overlap = len(q_tokens & t_tokens)
            if overlap > 0:
                for idx in doc_indices:
                    doc_scores[idx] += float(overlap)

        for idx, doc in enumerate(self._docs):
            content_tokens = _tokenize(doc.page_content)
            overlap = len(q_tokens & content_tokens)
            if overlap > 0:
                doc_scores[idx] += 0.25 * float(overlap)

        ranked_indices = sorted(doc_scores.keys(), key=lambda i: doc_scores[i], reverse=True)
        out: List[Document] = []
        for idx in ranked_indices:
            doc = self._docs[idx]
            if not is_doc_authorized(doc, user_context):
                continue
            meta = dict(doc.metadata or {})
            meta["retrieval_level"] = "global"
            meta["relevance_score"] = round(doc_scores[idx], 6)
            out.append(Document(page_content=doc.page_content, metadata=meta))
        return out

    def retrieve(
        self,
        query: str,
        mode: str = "dual",
        top_k: int = 5,
        user_context: Optional[Dict[str, Any]] = None,
    ) -> List[Document]:
        """Retrieve authorized INDEXED documents in local, global, or dual RRF mode."""
        if mode not in {"local", "global", "dual"}:
            raise ValueError(f"Unsupported LightRAGPilot mode: {mode!r}")
        if int(top_k) <= 0:
            return []
        if mode == "local":
            return self._local_retrieve(query, user_context)[: int(top_k)]
        if mode == "global":
            return self._global_retrieve(query, user_context)[: int(top_k)]

        local_docs = self._local_retrieve(query, user_context)
        global_docs = self._global_retrieve(query, user_context)
        return rrf_fuse([local_docs, global_docs], k_rrf=self.k_rrf, top_k=top_k, retrieval_level="dual")

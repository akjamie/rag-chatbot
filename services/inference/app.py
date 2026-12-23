"""Standalone HTTP inference microservice for BGE-M3 embedding and reranking.

WHY: Keeping PyTorch embedding/reranking models inside the FastAPI chat process
creates GIL/CPU contention that stalls SSE token streaming and heartbeats under
concurrency, and forces rag-chatbot and rag-chatbot-doc-preprocess to duplicate
gigabytes of model weights in RAM. Running them in this dedicated service lets
both repos share a single model instance and scale/restart independently.
"""

from __future__ import annotations

import os
import threading
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "BAAI/bge-m3")
RERANK_MODEL_NAME = os.getenv("RERANK_MODEL_NAME", "BAAI/bge-reranker-v2-m3")
USE_FP16 = os.getenv("INFERENCE_USE_FP16", "false").lower() in ("1", "true", "yes")

app = FastAPI(title="RAG Inference Service", version="1.0.0")

_embed_lock = threading.Lock()
_rerank_lock = threading.Lock()
_embedding_model = None
_rerank_model = None


def _load_embedding_model():
    global _embedding_model
    if _embedding_model is not None:
        return _embedding_model
    with _embed_lock:
        if _embedding_model is None:
            from langchain_huggingface import HuggingFaceEmbeddings

            _embedding_model = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)
        return _embedding_model


def _load_rerank_model():
    global _rerank_model
    if _rerank_model is not None:
        return _rerank_model
    with _rerank_lock:
        if _rerank_model is None:
            from FlagEmbedding import FlagReranker

            _rerank_model = FlagReranker(RERANK_MODEL_NAME, use_fp16=USE_FP16)
        return _rerank_model


class EmbedRequest(BaseModel):
    texts: List[str] = Field(..., min_length=1, max_length=256)
    normalize: bool = True


class EmbedResponse(BaseModel):
    embeddings: List[List[float]]
    model: str
    dim: int


class RerankRequest(BaseModel):
    query: str = Field(..., min_length=1)
    documents: List[str] = Field(..., min_length=1, max_length=256)
    normalize: bool = True


class RerankResponse(BaseModel):
    scores: List[float]
    model: str


@app.get("/health")
def health():
    return {
        "status": "ok",
        "embedding_model": EMBEDDING_MODEL_NAME,
        "embedding_loaded": _embedding_model is not None,
        "rerank_model": RERANK_MODEL_NAME,
        "rerank_loaded": _rerank_model is not None,
    }


@app.get("/readyz")
def readyz():
    return {
        "status": "ready",
        "embedding_loaded": _embedding_model is not None,
        "rerank_loaded": _rerank_model is not None,
    }


@app.post("/embed", response_model=EmbedResponse)
def embed(req: EmbedRequest):
    try:
        model = _load_embedding_model()
        vectors = model.embed_documents(req.texts)
        dim = len(vectors[0]) if vectors else 0
        return EmbedResponse(embeddings=vectors, model=EMBEDDING_MODEL_NAME, dim=dim)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Embedding failed: {exc}") from exc


@app.post("/rerank", response_model=RerankResponse)
def rerank(req: RerankRequest):
    try:
        model = _load_rerank_model()
        pairs = [[req.query, doc] for doc in req.documents]
        try:
            raw_scores = model.compute_score(pairs, normalize=req.normalize)
        except TypeError:
            raw_scores = model.compute_score(pairs)
        if hasattr(raw_scores, "tolist"):
            raw_scores = raw_scores.tolist()
        if isinstance(raw_scores, (int, float)):
            scores = [float(raw_scores)]
        else:
            scores = [float(s) for s in raw_scores]
        return RerankResponse(scores=scores, model=RERANK_MODEL_NAME)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Rerank failed: {exc}") from exc

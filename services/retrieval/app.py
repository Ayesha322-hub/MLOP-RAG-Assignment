"""Retrieval service: query -> embedding -> Qdrant top-k -> (optional) rerank.

* Query embeddings come from the embedding service (same model as indexing)
  and are cached in Redis, because popular questions repeat.
* Qdrant runs as a cluster. The service knows every node and fails over to
  the next one when a node is down; with replication_factor >= 2 every shard
  still has a live copy, so retrieval continues.
* Optional cross-encoder reranking (bonus): fetch top_k * factor candidates,
  rerank them, keep the best top_k.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import time
from typing import Any

from fastapi import HTTPException
from pydantic import BaseModel, Field
from qdrant_client import AsyncQdrantClient
from starlette.concurrency import run_in_threadpool

from ragcommon.config import env_bool, env_int, env_list, env_str
from ragcommon.http import UpstreamError, make_client, post_json
from ragcommon.metrics import (
    CACHE_EVENTS,
    QDRANT_ERRORS,
    RETRIEVAL_TOP_SCORE,
    RETRIEVED_CHUNKS,
    STAGE_LATENCY,
)
from ragcommon.web import create_app

EMBEDDING_URL = env_str("EMBEDDING_URL", "http://lb:8001")
QDRANT_URLS = env_list("QDRANT_URLS", "http://qdrant-1:6333,http://qdrant-2:6333,http://qdrant-3:6333")
DEFAULT_COLLECTION = env_str("QDRANT_COLLECTION", "policies_c512_o10")
QDRANT_TIMEOUT_S = env_int("QDRANT_TIMEOUT_S", 5)
NODE_COOLDOWN_S = env_int("QDRANT_NODE_COOLDOWN_S", 15)
EMBED_TIMEOUT_S = env_int("EMBED_TIMEOUT_S", 10)
REDIS_URL = env_str("REDIS_URL", "")
CACHE_TTL_S = env_int("EMBED_CACHE_TTL_S", 86400)
RERANK_DEFAULT = env_bool("RERANK_ENABLED", False)
RERANK_MODEL = env_str("RERANK_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2")
RERANK_FACTOR = env_int("RERANK_CANDIDATE_FACTOR", 3)
MODEL_CACHE_DIR = env_str("MODEL_CACHE_DIR", "/models")
EMBEDDING_MODEL = env_str("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")

http_client = make_client(EMBED_TIMEOUT_S)
qdrant_nodes = [AsyncQdrantClient(url=url, timeout=QDRANT_TIMEOUT_S) for url in QDRANT_URLS]
node_down_until = [0.0] * len(qdrant_nodes)
_rr = 0
_reranker = None
_reranker_lock = asyncio.Lock()

redis = None
if REDIS_URL:
    import redis.asyncio as aioredis

    redis = aioredis.from_url(REDIS_URL, socket_timeout=0.5, socket_connect_timeout=0.5)


async def with_qdrant(operation: str, call):
    """Run ``call(client)`` on a healthy node, failing over across the cluster."""
    global _rr
    now = time.monotonic()
    order = [(i + _rr) % len(qdrant_nodes) for i in range(len(qdrant_nodes))]
    _rr += 1
    # healthy nodes first; nodes in cooldown are tried last rather than never
    order.sort(key=lambda i: node_down_until[i] > now)
    last_error: Exception | None = None
    for index in order:
        try:
            return await call(qdrant_nodes[index])
        except Exception as exc:  # connection refused, timeout, 5xx
            last_error = exc
            node_down_until[index] = time.monotonic() + NODE_COOLDOWN_S
            QDRANT_ERRORS.labels(QDRANT_URLS[index], operation).inc()
            app.state.log.warning(
                "qdrant node failed, trying next",
                extra={"node": QDRANT_URLS[index], "operation": operation, "error": repr(exc)[:200]},
            )
    raise HTTPException(503, f"all Qdrant nodes failed for {operation}: {last_error!r}")


async def ready_check() -> dict:
    collections = await with_qdrant("ready", lambda c: c.get_collections())
    names = [c.name for c in collections.collections]
    return {"qdrant_collections": names, "default_collection_present": DEFAULT_COLLECTION in names}


app = create_app("retrieval", ready_check=ready_check)


class RetrieveRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(5, ge=1, le=50)
    collection: str | None = None
    rerank: bool | None = None


class RetrievedChunk(BaseModel):
    id: str
    text: str
    score: float
    rerank_score: float | None = None
    doc_id: str | None = None
    doc_name: str | None = None
    policy_type: str | None = None
    page_start: int | None = None
    page_end: int | None = None
    section: str | None = None
    chunk_index: int | None = None


class RetrieveResponse(BaseModel):
    chunks: list[RetrievedChunk]
    collection: str
    reranked: bool
    timings_ms: dict[str, float]


async def embed_query(text: str) -> tuple[list[float], bool]:
    key = "emb:" + hashlib.sha1(f"{EMBEDDING_MODEL}|{text}".encode()).hexdigest()
    if redis is not None:
        try:
            cached = await redis.get(key)
            if cached:
                CACHE_EVENTS.labels("query_embedding", "hit").inc()
                return json.loads(cached), True
            CACHE_EVENTS.labels("query_embedding", "miss").inc()
        except Exception:
            CACHE_EVENTS.labels("query_embedding", "error").inc()  # cache is optional
    result = await post_json(http_client, "embedding", f"{EMBEDDING_URL}/embed", {"texts": [text], "kind": "query"})
    vector = result["vectors"][0]
    if redis is not None:
        try:
            await redis.set(key, json.dumps(vector), ex=CACHE_TTL_S)
        except Exception:
            pass
    return vector, False


async def get_reranker():
    global _reranker
    async with _reranker_lock:
        if _reranker is None:
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            _reranker = await run_in_threadpool(TextCrossEncoder, model_name=RERANK_MODEL, cache_dir=MODEL_CACHE_DIR)
    return _reranker


def _to_chunk(point: Any) -> RetrievedChunk:
    payload = point.payload or {}
    return RetrievedChunk(
        id=str(point.id),
        text=payload.get("text", ""),
        score=float(point.score),
        doc_id=payload.get("doc_id"),
        doc_name=payload.get("doc_name"),
        policy_type=payload.get("policy_type"),
        page_start=payload.get("page_start"),
        page_end=payload.get("page_end"),
        section=payload.get("section"),
        chunk_index=payload.get("chunk_index"),
    )


@app.post("/retrieve", response_model=RetrieveResponse)
async def retrieve(request: RetrieveRequest) -> RetrieveResponse:
    collection = request.collection or DEFAULT_COLLECTION
    rerank = RERANK_DEFAULT if request.rerank is None else request.rerank
    timings: dict[str, float] = {}

    start = time.perf_counter()
    try:
        vector, cache_hit = await embed_query(request.query)
    except UpstreamError as exc:
        raise HTTPException(503, str(exc)) from exc
    timings["embedding_ms"] = round((time.perf_counter() - start) * 1000, 2)
    timings["embedding_cache_hit"] = float(cache_hit)

    limit = request.top_k * RERANK_FACTOR if rerank else request.top_k
    start = time.perf_counter()
    result = await with_qdrant(
        "search",
        lambda c: c.query_points(collection_name=collection, query=vector, limit=limit, with_payload=True),
    )
    search_s = time.perf_counter() - start
    STAGE_LATENCY.labels("qdrant_search").observe(search_s)
    timings["search_ms"] = round(search_s * 1000, 2)
    chunks = [_to_chunk(p) for p in result.points]

    if rerank and chunks:
        start = time.perf_counter()
        encoder = await get_reranker()
        scores = await run_in_threadpool(lambda: list(encoder.rerank(request.query, [c.text for c in chunks])))
        for chunk, score in zip(chunks, scores):
            chunk.rerank_score = float(score)
        chunks.sort(key=lambda c: c.rerank_score, reverse=True)
        chunks = chunks[: request.top_k]
        rerank_s = time.perf_counter() - start
        STAGE_LATENCY.labels("rerank").observe(rerank_s)
        timings["rerank_ms"] = round(rerank_s * 1000, 2)

    RETRIEVED_CHUNKS.observe(len(chunks))
    if chunks:
        RETRIEVAL_TOP_SCORE.observe(max(c.score for c in chunks))
    app.state.log.info(
        "retrieved",
        extra={
            "collection": collection,
            "top_k": request.top_k,
            "reranked": rerank,
            "returned": len(chunks),
            "top_score": round(max((c.score for c in chunks), default=0.0), 4),
            "doc_ids": sorted({c.doc_id for c in chunks if c.doc_id}),
            "chunk_ids": [c.id for c in chunks],
            **timings,
        },
    )
    return RetrieveResponse(chunks=chunks, collection=collection, reranked=rerank, timings_ms=timings)

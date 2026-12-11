"""API gateway: the public query endpoint of the online pipeline.

POST /query  ->  retrieval service  ->  (abstain?)  ->  generation service
             ->  answer + source citations + per-stage timings + token usage

* Abstains without calling the LLM when nothing relevant was retrieved
  (no chunks, or best similarity below ABSTAIN_MIN_SCORE); the LLM can also
  abstain when the context is not sufficient.
* Controlled backpressure: each replica accepts at most MAX_INFLIGHT
  concurrent queries and answers 503 + Retry-After beyond that instead of
  queueing until everything times out.
* Optional Redis answer cache (bonus) for repeated questions.
* Graceful failures: an unavailable dependency gives a clear JSON error, never
  a stack trace or a made-up answer.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import time

from fastapi import Header
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from ragcommon.config import env_bool, env_float, env_int, env_str
from ragcommon.http import UpstreamError, make_client, post_json
from ragcommon.logging_setup import request_id_var
from ragcommon.metrics import ABSTENTIONS, CACHE_EVENTS, QUERIES, STAGE_LATENCY
from ragcommon.web import create_app

RETRIEVAL_URL = env_str("RETRIEVAL_URL", "http://lb:8002")
GENERATION_URL = env_str("GENERATION_URL", "http://lb:8003")
DEFAULT_TOP_K = env_int("TOP_K", 5)
ABSTAIN_MIN_SCORE = env_float("ABSTAIN_MIN_SCORE", 0.55)
MAX_INFLIGHT = env_int("MAX_INFLIGHT", 64)
ALLOW_OVERRIDES = env_bool("ALLOW_QUERY_OVERRIDES", True)
RETRIEVAL_TIMEOUT_S = env_float("RETRIEVAL_TIMEOUT_S", 15)
GENERATION_TIMEOUT_S = env_float("GENERATION_TIMEOUT_S", 90)
REDIS_URL = env_str("REDIS_URL", "")
ANSWER_CACHE_TTL_S = env_int("ANSWER_CACHE_TTL_S", 3600)

client = make_client(max(RETRIEVAL_TIMEOUT_S, GENERATION_TIMEOUT_S), max_connections=200)
inflight = 0
inflight_lock = asyncio.Lock()

redis = None
if REDIS_URL:
    import redis.asyncio as aioredis

    redis = aioredis.from_url(REDIS_URL, socket_timeout=0.5, socket_connect_timeout=0.5)

UNAVAILABLE_MESSAGE = (
    "The answering service is temporarily unavailable. Please try again in a moment."
)

app = create_app(
    "gateway",
    description="Insurance policy question answering over UBL policy wordings (RAG).",
)


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000, examples=["Does motor insurance cover flood damage?"])
    top_k: int | None = Field(None, ge=1, le=20, description="Experiment override (ALLOW_QUERY_OVERRIDES)")
    collection: str | None = Field(None, description="Experiment override: Qdrant collection to query")
    rerank: bool | None = Field(None, description="Experiment override: cross-encoder reranking")
    use_cache: bool = True
    include_contexts: bool = Field(False, description="Return retrieved chunk texts (used by evaluation)")


class Citation(BaseModel):
    n: int
    doc_name: str | None
    doc_id: str | None
    page_start: int | None
    page_end: int | None
    section: str | None
    chunk_id: str
    score: float


class QueryResponse(BaseModel):
    request_id: str
    answer: str
    abstained: bool
    abstain_reason: str | None = None
    citations: list[Citation]
    contexts: list[str] | None = None
    model: str | None = None
    timings_ms: dict[str, float]
    usage: dict[str, float]
    cached: bool = False


def _cache_key(req: QueryRequest, top_k: int) -> str:
    raw = json.dumps([req.question.strip().lower(), top_k, req.collection, req.rerank], sort_keys=True)
    return "ans:" + hashlib.sha1(raw.encode()).hexdigest()


async def _cache_get(key: str) -> dict | None:
    if redis is None:
        return None
    try:
        value = await redis.get(key)
        CACHE_EVENTS.labels("answer", "hit" if value else "miss").inc()
        return json.loads(value) if value else None
    except Exception:
        CACHE_EVENTS.labels("answer", "error").inc()
        return None


async def _cache_set(key: str, value: dict) -> None:
    if redis is None:
        return
    try:
        await redis.set(key, json.dumps(value), ex=ANSWER_CACHE_TTL_S)
    except Exception:
        pass


class RetrieveOnlyRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    top_k: int | None = Field(None, ge=1, le=20)
    collection: str | None = None
    rerank: bool | None = None


@app.post("/retrieve", responses={503: {"description": "Retrieval unavailable"}})
async def retrieve_only(req: RetrieveOnlyRequest):
    """Retrieval without generation (no LLM cost): debugging and threshold calibration."""
    try:
        return await post_json(
            client,
            "retrieval",
            f"{RETRIEVAL_URL}/retrieve",
            {
                "query": req.question,
                "top_k": (req.top_k if ALLOW_OVERRIDES and req.top_k else DEFAULT_TOP_K),
                "collection": req.collection if ALLOW_OVERRIDES else None,
                "rerank": req.rerank if ALLOW_OVERRIDES else None,
            },
            timeout_s=RETRIEVAL_TIMEOUT_S,
        )
    except UpstreamError as exc:
        return JSONResponse({"error": "retrieval_unavailable", "message": str(exc)}, status_code=503)


@app.post("/query", response_model=QueryResponse, responses={503: {"description": "Busy or dependency unavailable"}})
async def query(req: QueryRequest, x_request_id: str | None = Header(None)):
    global inflight
    async with inflight_lock:
        if inflight >= MAX_INFLIGHT:
            QUERIES.labels("rejected").inc()
            return JSONResponse(
                {"error": "overloaded", "message": "Too many concurrent requests, retry shortly."},
                status_code=503,
                headers={"Retry-After": "1"},
            )
        inflight += 1
    try:
        return await _answer(req)
    finally:
        async with inflight_lock:
            inflight -= 1


async def _answer(req: QueryRequest):
    request_id = request_id_var.get()
    start = time.perf_counter()
    top_k = req.top_k if (ALLOW_OVERRIDES and req.top_k) else DEFAULT_TOP_K
    collection = req.collection if ALLOW_OVERRIDES else None
    rerank = req.rerank if ALLOW_OVERRIDES else None

    key = _cache_key(req, top_k)
    if req.use_cache:
        cached = await _cache_get(key)
        if cached:
            QUERIES.labels("cached").inc()
            cached.update(request_id=request_id, cached=True)
            if not req.include_contexts:
                cached["contexts"] = None
            return cached

    # 1) retrieval (query embedding + Qdrant search [+ rerank])
    try:
        retrieved = await post_json(
            client,
            "retrieval",
            f"{RETRIEVAL_URL}/retrieve",
            {"query": req.question, "top_k": top_k, "collection": collection, "rerank": rerank},
            timeout_s=RETRIEVAL_TIMEOUT_S,
        )
    except UpstreamError as exc:
        QUERIES.labels("error").inc()
        app.state.log.error("retrieval failed", extra={"error": str(exc)})
        return JSONResponse(
            {"error": "retrieval_unavailable", "message": UNAVAILABLE_MESSAGE, "request_id": request_id},
            status_code=503,
        )
    chunks = retrieved["chunks"]
    timings = {k: v for k, v in retrieved.get("timings_ms", {}).items()}
    timings["retrieval_ms"] = round((time.perf_counter() - start) * 1000, 2)
    top_score = max((c["score"] for c in chunks), default=0.0)
    citations_all = [
        Citation(
            n=i + 1,
            doc_name=c.get("doc_name"),
            doc_id=c.get("doc_id"),
            page_start=c.get("page_start"),
            page_end=c.get("page_end"),
            section=c.get("section"),
            chunk_id=c["id"],
            score=round(c["score"], 4),
        )
        for i, c in enumerate(chunks)
    ]
    contexts = [c["text"] for c in chunks] if req.include_contexts else None

    # 2) abstain early when retrieval found nothing relevant (no LLM call, no cost)
    if not chunks or top_score < ABSTAIN_MIN_SCORE:
        reason = "no_results" if not chunks else "low_similarity"
        ABSTENTIONS.labels(reason).inc()
        QUERIES.labels("abstained").inc()
        total = time.perf_counter() - start
        STAGE_LATENCY.labels("end_to_end").observe(total)
        timings["total_ms"] = round(total * 1000, 2)
        body = QueryResponse(
            request_id=request_id,
            answer=(
                "I could not find information about this in the indexed insurance policy documents, "
                "so I cannot answer it."
            ),
            abstained=True,
            abstain_reason=reason,
            citations=[],
            contexts=contexts,
            timings_ms=timings,
            usage={"input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0, "top_score": round(top_score, 4)},
        ).model_dump()
        app.state.log.info("abstained", extra={"reason": reason, "top_score": round(top_score, 4)})
        if req.use_cache:
            await _cache_set(key, body)
        return body

    # 3) generation
    gen_start = time.perf_counter()
    try:
        generated = await post_json(
            client,
            "generation",
            f"{GENERATION_URL}/generate",
            {
                "question": req.question,
                "contexts": [
                    {
                        "n": i + 1,
                        "text": c["text"],
                        "doc_name": c.get("doc_name"),
                        "page_start": c.get("page_start"),
                        "page_end": c.get("page_end"),
                        "section": c.get("section"),
                    }
                    for i, c in enumerate(chunks)
                ],
            },
            attempts=1,  # the generation service already retries the LLM API
            timeout_s=GENERATION_TIMEOUT_S,
        )
    except UpstreamError as exc:
        QUERIES.labels("error").inc()
        app.state.log.error("generation failed", extra={"error": str(exc)})
        return JSONResponse(
            {
                "error": "generation_unavailable",
                "message": UNAVAILABLE_MESSAGE,
                "request_id": request_id,
                "retrieved_sources": [c.model_dump() for c in citations_all],
            },
            status_code=503,
        )
    timings["generation_ms"] = round((time.perf_counter() - gen_start) * 1000, 2)
    timings["llm_ms"] = generated["llm_ms"]

    abstained = generated["abstained"]
    if abstained:
        ABSTENTIONS.labels("llm_insufficient_context").inc()
        QUERIES.labels("abstained").inc()
    else:
        QUERIES.labels("answered").inc()
    cited = set(generated["cited"])
    citations = [c for c in citations_all if c.n in cited] if not abstained else []

    total = time.perf_counter() - start
    STAGE_LATENCY.labels("end_to_end").observe(total)
    timings["total_ms"] = round(total * 1000, 2)
    body = QueryResponse(
        request_id=request_id,
        answer=generated["answer"],
        abstained=abstained,
        abstain_reason="llm_insufficient_context" if abstained else None,
        citations=citations,
        contexts=contexts,
        model=generated["model"],
        timings_ms=timings,
        usage={
            "input_tokens": generated["input_tokens"],
            "output_tokens": generated["output_tokens"],
            "cost_usd": generated["cost_usd"],
            "top_score": round(top_score, 4),
        },
    ).model_dump()
    app.state.log.info(
        "answered",
        extra={
            "abstained": abstained,
            "total_ms": timings["total_ms"],
            "cited_doc_ids": sorted({c.doc_id for c in citations if c.doc_id}),
        },
    )
    if req.use_cache:
        await _cache_set(key, body)
    return body

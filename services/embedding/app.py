"""Embedding service: turns texts into vectors with one open-source model.

The ingestion workers (passages) and the retrieval service (queries) both call
this service, so indexing and querying always use the same model and
preprocessing. The service is stateless and runs as several replicas behind
the nginx load balancer.

Backends:
  fastembed (default) - BAAI/bge-small-en-v1.5 (384-d) on ONNX Runtime, CPU only.
  hash                - deterministic hashed bag-of-words, for tests without
                        model downloads. Never use it for real results.
"""
from __future__ import annotations

import asyncio
import hashlib
import math
import re
import time
from typing import Literal

from fastapi import HTTPException
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from ragcommon.config import env_int, env_str
from ragcommon.metrics import EMBEDDED_TEXTS, STAGE_LATENCY
from ragcommon.web import create_app

BACKEND = env_str("EMBEDDING_BACKEND", "fastembed")
MODEL_NAME = env_str("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
CACHE_DIR = env_str("MODEL_CACHE_DIR", "/models")
THREADS = env_int("EMBED_THREADS", 2)
MAX_BATCH = env_int("EMBED_MAX_BATCH", 256)
MAX_PARALLEL = env_int("EMBED_MAX_PARALLEL", 2)
HASH_DIM = 384


class HashEmbedder:
    """Hashed bag-of-words; only for offline tests."""

    dim = HASH_DIM

    def _vector(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            digest = hashlib.md5(word.encode()).digest()
            vec[int.from_bytes(digest[:4], "little") % self.dim] += 1.0 if digest[4] % 2 else -1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed(self, texts: list[str], kind: str) -> list[list[float]]:
        return [self._vector(t) for t in texts]


class FastEmbedder:
    def __init__(self) -> None:
        from fastembed import TextEmbedding

        self.model = TextEmbedding(model_name=MODEL_NAME, cache_dir=CACHE_DIR, threads=THREADS)
        self.dim = len(next(iter(self.model.embed(["dimension probe"]))))

    def embed(self, texts: list[str], kind: str) -> list[list[float]]:
        # query_embed / passage_embed apply the model's own query/passage conventions
        generator = self.model.query_embed(texts) if kind == "query" else self.model.passage_embed(texts)
        return [vector.tolist() for vector in generator]


embedder = HashEmbedder() if BACKEND == "hash" else FastEmbedder()
limiter = asyncio.Semaphore(MAX_PARALLEL)


async def ready_check() -> dict:
    return {"backend": BACKEND, "model": MODEL_NAME if BACKEND != "hash" else "hash", "dim": embedder.dim}


app = create_app("embedding", ready_check=ready_check)
app.state.log.info("embedding model loaded", extra={"backend": BACKEND, "model": MODEL_NAME, "dim": embedder.dim})


class EmbedRequest(BaseModel):
    texts: list[str] = Field(min_length=1)
    kind: Literal["query", "passage"] = "passage"


class EmbedResponse(BaseModel):
    vectors: list[list[float]]
    dim: int
    model: str
    duration_ms: float


@app.post("/embed", response_model=EmbedResponse)
async def embed(request: EmbedRequest) -> EmbedResponse:
    if len(request.texts) > MAX_BATCH:
        raise HTTPException(413, f"batch too large: {len(request.texts)} > {MAX_BATCH}")
    start = time.perf_counter()
    # CPU-bound work in a thread; the semaphore stops one replica from oversubscribing its CPUs
    async with limiter:
        vectors = await run_in_threadpool(embedder.embed, request.texts, request.kind)
    elapsed = time.perf_counter() - start
    STAGE_LATENCY.labels("embedding").observe(elapsed)
    EMBEDDED_TEXTS.labels(request.kind).inc(len(request.texts))
    return EmbedResponse(
        vectors=vectors,
        dim=embedder.dim,
        model=MODEL_NAME if BACKEND != "hash" else "hash",
        duration_ms=round(elapsed * 1000, 2),
    )


@app.get("/info")
async def info() -> dict:
    return await ready_check()

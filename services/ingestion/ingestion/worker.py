"""Ingestion worker: takes jobs from the Redis queue and indexes documents.

Run several workers (docker compose --scale ingestion-worker=N) to ingest in
parallel. Workers never touch the online services except the embedding
service, so queries keep working while documents are being indexed.

Per job: hash file -> duplicate check -> parse (OCR fallback, cached by hash)
-> clean -> chunk -> embed in batches -> upsert into Qdrant -> drop the
previous version of the same document (version swap) -> registry update.
A failing document is logged, marked failed and moved to data/failed; the
worker carries on with the next job.
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import signal
import socket
import time
from pathlib import Path

import httpx
from prometheus_client import start_http_server
from qdrant_client.http import models as qm
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential_jitter

from ragcommon.config import env_int, env_str
from ragcommon.logging_setup import request_id_var, setup_logging
from ragcommon.metrics import INGEST_CHUNKS, INGEST_DOCS, INGEST_DURATION, INGEST_QUEUE

from . import store
from .chunking import chunk_paragraphs, embedding_text, point_id
from .cleaning import clean_pages
from .common import (
    DATA_DIR,
    QUEUE,
    doc_title_for,
    file_sha256,
    get_redis,
    policy_type_for,
    read_job,
    update_job,
)
from .parsing import InvalidDocument, Page, parse_document

log: logging.Logger = setup_logging("ingestion-worker")

EMBEDDING_URL = env_str("EMBEDDING_URL", "http://lb:8001")
EMBED_BATCH = env_int("INGEST_EMBED_BATCH", 32)
UPSERT_BATCH = env_int("INGEST_UPSERT_BATCH", 128)
METRICS_PORT = env_int("METRICS_PORT", 9100)
WORKER_ID = os.getenv("WORKER_ID") or socket.gethostname()  # container hostname in Docker
PROCESSING = f"ingest:processing:{WORKER_ID}"
TEXT_CACHE = DATA_DIR / "cache" / "text"
FAILED_DIR = DATA_DIR / "failed"

_stop = False


def _handle_stop(*_):
    global _stop
    _stop = True
    log.info("shutdown requested; finishing current job")


signal.signal(signal.SIGTERM, _handle_stop)
signal.signal(signal.SIGINT, _handle_stop)

http = httpx.Client(timeout=httpx.Timeout(60.0, connect=5.0))


@retry(
    stop=stop_after_attempt(4),
    wait=wait_exponential_jitter(initial=0.5, max=8),
    retry=retry_if_exception_type((httpx.TransportError, httpx.HTTPStatusError)),
    reraise=True,
)
def embed_batch(texts: list[str]) -> list[list[float]]:
    response = http.post(
        f"{EMBEDDING_URL}/embed",
        json={"texts": texts, "kind": "passage"},
        headers={"X-Request-ID": request_id_var.get()},
    )
    response.raise_for_status()
    return response.json()["vectors"]


def embedding_dim() -> int:
    return len(embed_batch(["dimension probe"])[0])


def load_pages(path: Path, doc_id: str) -> tuple[list[Page], bool]:
    """Parse once per file content; OCR is slow, so experiments reuse the cache."""
    TEXT_CACHE.mkdir(parents=True, exist_ok=True)
    cache_file = TEXT_CACHE / f"{doc_id}.json"
    if cache_file.exists():
        data = json.loads(cache_file.read_text(encoding="utf-8"))
        return [Page(**page) for page in data], True
    pages = parse_document(path)
    cache_file.write_text(json.dumps([page.__dict__ for page in pages], ensure_ascii=False), encoding="utf-8")
    return pages, False


def process(job: dict) -> dict:
    path = Path(job["path"])
    collection = job["collection"]
    filename = job["filename"]
    if not path.exists():
        raise InvalidDocument(f"file not found: {path}")

    doc_id = file_sha256(path)[:32]
    doc_name = doc_title_for(filename)
    r = get_redis()
    registry = f"ingest:registry:{collection}"

    # duplicate check: same content already indexed in this collection
    if not job.get("force"):
        if r.hget(registry, doc_name) == doc_id or store.count_doc_points(collection, doc_id) > 0:
            r.hset(registry, doc_name, doc_id)
            return {"status": "skipped_duplicate", "doc_id": doc_id, "doc_name": doc_name}

    start = time.perf_counter()
    pages, from_cache = load_pages(path, doc_id)
    parse_s = time.perf_counter() - start
    paragraphs = clean_pages(pages)
    chunks = chunk_paragraphs(paragraphs, int(job["chunk_size"]), float(job["overlap_pct"]))
    if not chunks:
        raise InvalidDocument("document produced no chunks after cleaning")

    store.ensure_collection(collection, embedding_dim())
    policy_type = policy_type_for(filename)
    previous_doc_id = r.hget(registry, doc_name)

    embed_s = 0.0
    points: list[qm.PointStruct] = []
    for i in range(0, len(chunks), EMBED_BATCH):
        batch = chunks[i : i + EMBED_BATCH]
        t0 = time.perf_counter()
        vectors = embed_batch([embedding_text(doc_name, c.section, c.text) for c in batch])
        embed_s += time.perf_counter() - t0
        for chunk, vector in zip(batch, vectors):
            points.append(
                qm.PointStruct(
                    id=point_id(doc_id, collection, chunk.index),
                    vector=vector,
                    payload={
                        "text": chunk.text,
                        "doc_id": doc_id,
                        "doc_name": doc_name,
                        "source_file": filename,
                        "policy_type": policy_type,
                        "page_start": chunk.page_start,
                        "page_end": chunk.page_end,
                        "section": chunk.section,
                        "chunk_index": chunk.index,
                        "token_count": chunk.token_count,
                        "chunk_size": int(job["chunk_size"]),
                        "overlap_pct": float(job["overlap_pct"]),
                        "ingested_at": int(time.time()),
                    },
                )
            )

    t0 = time.perf_counter()
    for i in range(0, len(points), UPSERT_BATCH):
        store.upsert(collection, points[i : i + UPSERT_BATCH])
    upsert_s = time.perf_counter() - t0

    # version swap: the new version is fully indexed before the old one is removed,
    # so queries never see the document disappear
    replaced = None
    if previous_doc_id and previous_doc_id != doc_id:
        store.delete_doc(collection, previous_doc_id)
        replaced = previous_doc_id
    r.hset(registry, doc_name, doc_id)
    INGEST_CHUNKS.labels(collection).inc(len(points))

    return {
        "status": "done",
        "doc_id": doc_id,
        "doc_name": doc_name,
        "pages": len(pages),
        "ocr_pages": sum(1 for p in pages if p.method == "ocr"),
        "text_cache_hit": from_cache,
        "chunks": len(points),
        "replaced_doc_id": replaced,
        "timings_s": {"parse": round(parse_s, 2), "embed": round(embed_s, 2), "upsert": round(upsert_s, 2)},
    }


def requeue_leftovers(r) -> None:
    """Jobs this worker had taken before a crash/restart go back to the queue."""
    while True:
        job_id = r.rpoplpush(PROCESSING, QUEUE)
        if job_id is None:
            break
        log.warning("re-queued unfinished job", extra={"job_id": job_id})


def main() -> None:
    start_http_server(METRICS_PORT)
    r = get_redis()
    requeue_leftovers(r)
    log.info("worker started", extra={"worker": WORKER_ID})
    while not _stop:
        try:
            INGEST_QUEUE.set(r.llen(QUEUE))
            job_id = r.blmove(QUEUE, PROCESSING, timeout=5, src="LEFT", dest="RIGHT")
        except Exception as exc:  # Redis briefly unavailable
            log.error("queue unavailable", extra={"error": repr(exc)[:200]})
            time.sleep(2)
            continue
        if job_id is None:
            continue
        job = read_job(r, job_id)
        if job is None:
            r.lrem(PROCESSING, 1, job_id)
            continue
        token = request_id_var.set(f"ingest-{job_id}")
        update_job(r, job_id, status="running", worker=WORKER_ID, started_at=time.time())
        log.info("job started", extra={"job_id": job_id, "doc_file": job["filename"], "collection": job["collection"]})
        start = time.perf_counter()
        try:
            result = process(job)
            elapsed = time.perf_counter() - start
            INGEST_DOCS.labels(result["status"]).inc()
            if result["status"] == "done":
                INGEST_DURATION.observe(elapsed)
            update_job(r, job_id, **result, finished_at=time.time(), duration_s=round(elapsed, 2))
            log.info("job finished", extra={"job_id": job_id, "duration_s": round(elapsed, 2), **result})
        except Exception as exc:
            elapsed = time.perf_counter() - start
            reason = "invalid_document" if isinstance(exc, InvalidDocument) else "error"
            INGEST_DOCS.labels(f"failed_{reason}").inc()
            update_job(r, job_id, status="failed", error=str(exc)[:500], reason=reason, finished_at=time.time())
            log.error(
                "job failed",
                extra={"job_id": job_id, "doc_file": job.get("filename"), "reason": reason, "error": str(exc)[:500]},
                exc_info=reason == "error",
            )
            try:
                FAILED_DIR.mkdir(parents=True, exist_ok=True)
                src = Path(job["path"])
                if src.exists() and "uploads" in src.parts:
                    shutil.move(str(src), FAILED_DIR / src.name)
            except Exception:
                pass
        finally:
            r.lrem(PROCESSING, 1, job_id)
            request_id_var.reset(token)
    log.info("worker stopped")


if __name__ == "__main__":
    main()

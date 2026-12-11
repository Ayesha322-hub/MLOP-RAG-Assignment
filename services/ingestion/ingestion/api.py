"""Ingestion API: accepts documents and queues them for the workers.

Uploading only stores the file and enqueues a job (202 Accepted); the heavy
work (OCR, embedding, indexing) happens in the workers, so this API stays fast
and the online query path is never blocked.
"""
from __future__ import annotations

import re
import uuid
from pathlib import Path

from fastapi import File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from ragcommon.config import env_int
from ragcommon.metrics import INGEST_QUEUE
from ragcommon.web import create_app

from . import store
from .common import (
    DATA_DIR,
    DEFAULT_COLLECTION,
    QUEUE,
    collection_name,
    doc_title_for,
    file_sha256,
    get_redis,
    new_job,
    read_job,
)

MAX_UPLOAD_MB = env_int("MAX_UPLOAD_MB", 50)
ALLOWED_SUFFIXES = {".pdf", ".txt", ".md"}
UPLOAD_DIR = DATA_DIR / "uploads"
RAW_DIR = DATA_DIR / "raw"


async def ready_check() -> dict:
    r = get_redis()
    r.ping()
    return {"queue_length": r.llen(QUEUE)}


app = create_app("ingestion-api", ready_check=ready_check)


def _resolve_collection(collection: str | None, chunk_size: int, overlap_pct: float) -> str:
    if collection:
        if not re.fullmatch(r"[A-Za-z0-9_\-]{1,64}", collection):
            raise HTTPException(422, "invalid collection name")
        return collection
    return collection_name(chunk_size, overlap_pct)


@app.post("/documents", status_code=202)
async def upload_document(
    file: UploadFile = File(...),
    chunk_size: int = Form(512),
    overlap_pct: float = Form(10.0),
    collection: str | None = Form(None),
    force: bool = Form(False),
):
    """Upload one document. Returns a job ID, or `duplicate` if this exact file is already indexed."""
    name = Path(file.filename or "upload").name
    if Path(name).suffix.lower() not in ALLOWED_SUFFIXES:
        raise HTTPException(415, f"unsupported file type; allowed: {sorted(ALLOWED_SUFFIXES)}")
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    target = UPLOAD_DIR / f"{uuid.uuid4().hex[:8]}_{re.sub(r'[^A-Za-z0-9._-]', '_', name)}"
    size = 0
    with target.open("wb") as out:
        while chunk := await file.read(1 << 20):
            size += len(chunk)
            if size > MAX_UPLOAD_MB * 1024 * 1024:
                out.close()
                target.unlink(missing_ok=True)
                raise HTTPException(413, f"file larger than {MAX_UPLOAD_MB} MB")
            out.write(chunk)
    coll = _resolve_collection(collection, chunk_size, overlap_pct)
    r = get_redis()
    doc_id = file_sha256(target)[:32]
    if not force and r.hget(f"ingest:registry:{coll}", doc_title_for(name)) == doc_id:
        target.unlink(missing_ok=True)
        app.state.log.info("duplicate upload ignored", extra={"doc_file": name, "doc_id": doc_id, "collection": coll})
        return {"status": "duplicate", "doc_id": doc_id, "collection": coll}
    job_id = new_job(r, target, name, coll, chunk_size, overlap_pct, force)
    INGEST_QUEUE.set(r.llen(QUEUE))
    app.state.log.info("document queued", extra={"job_id": job_id, "doc_file": name, "collection": coll, "bytes": size})
    return {"status": "queued", "job_id": job_id, "collection": coll}


class DirectoryIngest(BaseModel):
    chunk_size: int = Field(512, ge=32, le=4096)
    overlap_pct: float = Field(10.0, ge=0, lt=50)
    collection: str | None = None
    force: bool = False


@app.post("/ingest/raw", status_code=202)
async def ingest_raw_directory(body: DirectoryIngest):
    """Queue every document in data/raw (the dataset snapshot) for one chunking configuration."""
    files = sorted(
        p for p in RAW_DIR.glob("*")
        if p.suffix.lower() in ALLOWED_SUFFIXES and not p.name.lower().startswith("readme")
    )
    if not files:
        raise HTTPException(404, f"no documents found in {RAW_DIR}")
    coll = _resolve_collection(body.collection, body.chunk_size, body.overlap_pct)
    r = get_redis()
    jobs = [
        {"file": p.name, "job_id": new_job(r, p, p.name, coll, body.chunk_size, body.overlap_pct, body.force)}
        for p in files
    ]
    INGEST_QUEUE.set(r.llen(QUEUE))
    return {"collection": coll, "jobs": jobs}


@app.get("/jobs/{job_id}")
async def job_status(job_id: str):
    job = read_job(get_redis(), job_id)
    if job is None:
        raise HTTPException(404, "job not found")
    return job


@app.get("/documents")
async def list_documents(collection: str = DEFAULT_COLLECTION):
    return {"collection": collection, "documents": get_redis().hgetall(f"ingest:registry:{collection}")}


@app.get("/collections/{name}")
async def collection_info(name: str):
    try:
        return store.collection_stats(name)
    except Exception as exc:
        raise HTTPException(404, f"collection not available: {exc}") from exc


@app.get("/queue")
async def queue_info():
    r = get_redis()
    return {"queued": r.llen(QUEUE)}

"""Queue, job state and document registry shared by the ingestion API and workers.

Redis holds:
  ingest:queue                 list of pending job IDs (FIFO)
  ingest:processing:<worker>   jobs a worker has taken (re-queued if it restarts)
  ingest:job:<id>              hash with the job description and status
  ingest:registry:<collection> hash  doc_name -> doc_id (sha256 of the file)
"""
from __future__ import annotations

import hashlib
import json
import re
import time
import uuid
from pathlib import Path

import redis

from ragcommon.config import env_str

REDIS_URL = env_str("REDIS_URL", "redis://redis:6379/0")
DATA_DIR = Path(env_str("DATA_DIR", "/data"))
DEFAULT_COLLECTION = env_str("QDRANT_COLLECTION", "policies_c512_o10")
QUEUE = "ingest:queue"

POLICY_TYPES = [
    ("international", "international_travel"),
    ("schedule", "international_travel"),  # "Policy-Wording-ScheduleEx.-Countries.pdf"
    ("domestic", "domestic_travel"),
    ("air-travel", "domestic_travel"),
    ("motor", "motor"),
    ("home", "home"),
    ("accident", "personal_accident"),
]
DOC_TITLES = {
    "international_travel": "International Air Travel Policy Wording",
    "domestic_travel": "Domestic Air Travel Policy Wording",
    "motor": "Motor Insurance Policy Wording",
    "home": "Home Insurance Policy Wording",
    "personal_accident": "Personal Accident Insurance Policy Wording",
}


def get_redis() -> redis.Redis:
    return redis.Redis.from_url(REDIS_URL, decode_responses=True, socket_timeout=10)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def policy_type_for(filename: str) -> str:
    lowered = filename.lower()
    for needle, policy_type in POLICY_TYPES:
        if needle in lowered:
            return policy_type
    return "other"


def doc_title_for(filename: str) -> str:
    policy_type = policy_type_for(filename)
    if policy_type in DOC_TITLES:
        return DOC_TITLES[policy_type]
    stem = Path(filename).stem
    return re.sub(r"[-_]+", " ", stem).strip().title()


def collection_name(chunk_size: int, overlap_pct: float) -> str:
    return f"policies_c{chunk_size}_o{int(round(overlap_pct))}"


def new_job(r: redis.Redis, path: Path, original_name: str, collection: str, chunk_size: int, overlap_pct: float, force: bool) -> str:
    job_id = uuid.uuid4().hex[:12]
    job = {
        "job_id": job_id,
        "path": str(path),
        "filename": original_name,
        "collection": collection,
        "chunk_size": chunk_size,
        "overlap_pct": overlap_pct,
        "force": int(force),
        "status": "queued",
        "created_at": time.time(),
    }
    r.hset(f"ingest:job:{job_id}", mapping={k: json.dumps(v) for k, v in job.items()})
    r.expire(f"ingest:job:{job_id}", 7 * 86400)
    r.rpush(QUEUE, job_id)
    return job_id


def read_job(r: redis.Redis, job_id: str) -> dict | None:
    raw = r.hgetall(f"ingest:job:{job_id}")
    return {k: json.loads(v) for k, v in raw.items()} if raw else None


def update_job(r: redis.Redis, job_id: str, **fields) -> None:
    r.hset(f"ingest:job:{job_id}", mapping={k: json.dumps(v) for k, v in fields.items()})

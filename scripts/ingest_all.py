"""Index the dataset snapshot (data/raw) for the default configuration and wait.

    python scripts/ingest_all.py                       # 512 tokens, 10% overlap
    python scripts/ingest_all.py --chunk-size 256 --overlap 20
"""
from __future__ import annotations

import argparse
import time

import httpx


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ingest-api", default="http://localhost:8090")
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--overlap", type=float, default=10)
    parser.add_argument("--collection")
    parser.add_argument("--force", action="store_true", help="re-index even if already indexed")
    args = parser.parse_args()

    with httpx.Client(timeout=60) as client:
        body = {"chunk_size": args.chunk_size, "overlap_pct": args.overlap, "force": args.force}
        if args.collection:
            body["collection"] = args.collection
        response = client.post(f"{args.ingest_api}/ingest/raw", json=body)
        response.raise_for_status()
        data = response.json()
        print(f"collection {data['collection']}: {len(data['jobs'])} documents queued")
        start = time.time()
        pending = {j["job_id"]: j["file"] for j in data["jobs"]}
        while pending:
            time.sleep(3)
            for job_id, name in list(pending.items()):
                job = client.get(f"{args.ingest_api}/jobs/{job_id}").json()
                if job.get("status") in ("done", "skipped_duplicate", "failed"):
                    extra = job.get("error") or f"{job.get('chunks', 0)} chunks, {job.get('ocr_pages', 0)} OCR pages"
                    print(f"  {job['status']:<18} {name}  ({extra})")
                    pending.pop(job_id)
        print(f"finished in {time.time() - start:.0f}s")
        print(client.get(f"{args.ingest_api}/collections/{data['collection']}").json())


if __name__ == "__main__":
    main()

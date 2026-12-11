"""Reliability and fault-tolerance tests (section 9 of the brief).

    python scripts/fault_tests.py                 # all scenarios
    python scripts/fault_tests.py --only llm_down duplicate

Each scenario injects a failure with the Docker CLI, sends real requests and
checks the expected behaviour. Results: scripts/results/fault_tests.json and
fault_tests.md (paste into the report). The stack must be running and indexed.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import subprocess
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "scripts" / "results"
API = "http://localhost:8080"
INGEST = "http://localhost:8090"
QUESTIONS = [
    "What risks are covered under the motor insurance policy?",
    "Does home insurance cover theft?",
    "What documents are required to submit a motor insurance claim?",
    "Does international travel insurance cover medical emergencies?",
]


def sh(*cmd: str, env: dict | None = None, check: bool = True) -> str:
    print("$", " ".join(cmd))
    result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, env={**os.environ, **(env or {})})
    if check and result.returncode != 0:
        raise RuntimeError(result.stderr.strip())
    return result.stdout.strip()


def containers(service: str) -> list[str]:
    return [c for c in sh("docker", "compose", "ps", "-q", service).splitlines() if c]


def ask_many(n: int, question: str | None = None, timeout: float = 90) -> dict:
    codes: dict[str, int] = {}
    latencies = []
    with httpx.Client(timeout=timeout) as client:
        for _ in range(n):
            start = time.perf_counter()
            try:
                r = client.post(f"{API}/query", json={"question": question or random.choice(QUESTIONS), "use_cache": False})
                key = str(r.status_code)
            except httpx.HTTPError as exc:
                key = type(exc).__name__
            latencies.append(round(time.perf_counter() - start, 2))
            codes[key] = codes.get(key, 0) + 1
    return {"status_codes": codes, "success_rate": round(codes.get("200", 0) / n, 3), "max_latency_s": max(latencies)}


def wait_healthy(service: str, timeout_s: int = 120) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        out = sh("docker", "compose", "ps", service, "--format", "{{.Status}}", check=False)
        if out and all("healthy" in line and "unhealthy" not in line for line in out.splitlines()):
            return
        time.sleep(3)


# ----------------------------------------------------------------- scenarios
def embedding_replica_down() -> dict:
    sh("docker", "compose", "up", "-d", "--no-deps", "--scale", "embedding=2", "embedding")
    wait_healthy("embedding")
    victim = containers("embedding")[0]
    sh("docker", "stop", victim)
    try:
        result = ask_many(20)
    finally:
        sh("docker", "start", victim)
    return {
        "scenario": "Embedding replica fails",
        "expected": "Requests are routed to the remaining replica",
        "action": f"docker stop {victim[:12]} (1 of 2 embedding replicas), 20 queries",
        **result,
        "passed": result["success_rate"] >= 0.95,
    }


def qdrant_node_down() -> dict:
    sh("docker", "compose", "stop", "qdrant-3")
    try:
        time.sleep(3)
        result = ask_many(20)
    finally:
        sh("docker", "compose", "start", "qdrant-3")
    return {
        "scenario": "Qdrant node fails",
        "expected": "Retrieval continues from shard replicas (replication_factor=2)",
        "action": "docker compose stop qdrant-3, 20 queries",
        **result,
        "passed": result["success_rate"] >= 0.95,
    }


def llm_down() -> dict:
    # unroutable address: every LLM call times out -> bounded retries -> graceful 503
    env = {"GROQ_BASE_URL": "http://10.255.255.1:9/v1", "LLM_TIMEOUT_S": "3", "LLM_PROVIDER": "groq"}
    sh("docker", "compose", "up", "-d", "--no-deps", "--force-recreate", "generation", env=env)
    wait_healthy("generation")
    try:
        with httpx.Client(timeout=120) as client:
            start = time.perf_counter()
            r = client.post(f"{API}/query", json={"question": QUESTIONS[0], "use_cache": False})
            elapsed = time.perf_counter() - start
            body = r.json()
    finally:
        sh("docker", "compose", "up", "-d", "--no-deps", "--force-recreate", "generation")
        wait_healthy("generation")
    graceful = r.status_code == 503 and body.get("error") == "generation_unavailable"
    return {
        "scenario": "LLM API unavailable",
        "expected": "Bounded retries, then a graceful error response",
        "action": "generation recreated with an unreachable GROQ_BASE_URL (3 s timeout, 3 attempts)",
        "status_code": r.status_code,
        "response": body.get("message"),
        "error": body.get("error"),
        "elapsed_s": round(elapsed, 1),
        "passed": graceful and elapsed < 60,
    }


def _wait_job(client: httpx.Client, job_id: str, timeout_s: int = 300) -> dict:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        job = client.get(f"{INGEST}/jobs/{job_id}").json()
        if job.get("status") in ("done", "failed", "skipped_duplicate"):
            return job
        time.sleep(2)
    return {"status": "timeout"}


def invalid_document() -> dict:
    with httpx.Client(timeout=60) as client:
        r = client.post(
            f"{INGEST}/documents",
            files={"file": ("broken-policy.pdf", os.urandom(4096), "application/pdf")},
            data={"collection": "fault_test_invalid"},
        )
        job = _wait_job(client, r.json()["job_id"])
        queue = client.get(f"{INGEST}/queue").json()
    workers_up = len(containers("ingestion-worker"))
    return {
        "scenario": "Invalid document uploaded",
        "expected": "Failure is logged, ingestion keeps running",
        "action": "upload 4 KB of random bytes named broken-policy.pdf",
        "job_status": job.get("status"),
        "job_error": job.get("error"),
        "workers_running_after": workers_up,
        "queue": queue,
        "passed": job.get("status") == "failed" and workers_up > 0,
    }


def duplicate_document() -> dict:
    raw = sorted((ROOT / "data" / "raw").glob("*.pdf"))
    if not raw:
        return {"scenario": "Duplicate document uploaded", "passed": False, "error": "no PDF in data/raw"}
    path = raw[0]
    with httpx.Client(timeout=120) as client:
        responses = []
        for _ in range(2):
            with path.open("rb") as fh:
                r = client.post(f"{INGEST}/documents", files={"file": (path.name, fh, "application/pdf")})
            body = r.json()
            if body.get("job_id"):
                body["job"] = _wait_job(client, body["job_id"], 900)
            responses.append(body)
    second = responses[1]
    status_second = second.get("status") if "job" not in second else second["job"].get("status")
    return {
        "scenario": "Duplicate document uploaded",
        "expected": "Duplicate is detected and not indexed again",
        "action": f"upload {path.name} twice into the default collection",
        "first": responses[0].get("status") if "job" not in responses[0] else responses[0]["job"].get("status"),
        "second": status_second,
        "passed": status_second in ("duplicate", "skipped_duplicate"),
    }


async def _burst(n: int) -> dict:
    codes: dict[str, int] = {}
    async with httpx.AsyncClient(timeout=180) as client:
        async def one():
            try:
                r = await client.post(f"{API}/query", json={"question": random.choice(QUESTIONS), "use_cache": False})
                key = f"{r.status_code}" + (" overloaded" if "overloaded" in r.text else "")
            except httpx.HTTPError as exc:
                key = type(exc).__name__
            codes[key] = codes.get(key, 0) + 1

        start = time.perf_counter()
        await asyncio.gather(*(one() for _ in range(n)))
        return {"status_codes": codes, "elapsed_s": round(time.perf_counter() - start, 1)}


def high_load() -> dict:
    result = asyncio.run(_burst(300))
    codes = result["status_codes"]
    timeouts = sum(v for k, v in codes.items() if "Timeout" in k or "Error" in k)
    return {
        "scenario": "High concurrent load",
        "expected": "Load balancing / controlled backpressure (fast 503 + Retry-After, no hangs)",
        "action": "300 simultaneous queries",
        **result,
        "passed": timeouts == 0,
    }


def no_context() -> dict:
    checks = []
    with httpx.Client(timeout=90) as client:
        for q in ["What is the price of Bitcoin today?", "Does travel insurance cover damage to a spacecraft?"]:
            body = client.post(f"{API}/query", json={"question": q, "use_cache": False}).json()
            checks.append({"question": q, "abstained": body.get("abstained"), "reason": body.get("abstain_reason")})
    return {
        "scenario": "Relevant context unavailable",
        "expected": "Abstain instead of generating an unsupported answer",
        "checks": checks,
        "passed": all(c["abstained"] for c in checks),
    }


def availability_during_ingestion() -> dict:
    with httpx.Client(timeout=60) as client:
        r = client.post(f"{INGEST}/ingest/raw", json={"chunk_size": 384, "overlap_pct": 10, "collection": "fault_test_reindex", "force": True})
        jobs = [j["job_id"] for j in r.json().get("jobs", [])]
    result = ask_many(25)
    with httpx.Client(timeout=60) as client:
        states = [_wait_job(client, j, 900).get("status") for j in jobs]
    return {
        "scenario": "Online availability during ingestion",
        "expected": "Queries keep succeeding while documents are indexed",
        "action": f"re-index data/raw into a new collection ({len(jobs)} jobs) while sending 25 queries",
        **result,
        "ingestion_jobs": states,
        "passed": result["success_rate"] >= 0.95,
    }


SCENARIOS = {
    "embedding_down": embedding_replica_down,
    "qdrant_down": qdrant_node_down,
    "llm_down": llm_down,
    "invalid_doc": invalid_document,
    "duplicate": duplicate_document,
    "high_load": high_load,
    "no_context": no_context,
    "during_ingestion": availability_during_ingestion,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="*", choices=list(SCENARIOS))
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    results = []
    for name in args.only or list(SCENARIOS):
        print(f"\n=== {name}")
        try:
            result = SCENARIOS[name]()
        except Exception as exc:
            result = {"scenario": name, "passed": False, "error": repr(exc)}
        result["id"] = name
        results.append(result)
        print(json.dumps(result, indent=2))
    (OUT / "fault_tests.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    lines = ["| Scenario | Expected | Observed | Result |", "|---|---|---|---|"]
    for r in results:
        observed = {k: v for k, v in r.items() if k not in ("scenario", "expected", "passed", "id", "action")}
        lines.append(f"| {r.get('scenario')} | {r.get('expected', '')} | `{json.dumps(observed)[:220]}` | {'PASS' if r.get('passed') else 'FAIL'} |")
    (OUT / "fault_tests.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

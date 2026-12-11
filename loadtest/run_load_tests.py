"""Load and scalability test: 1, 2 and 4 replicas x 1/10/25/50/100 users.

    python loadtest/run_load_tests.py --mode mock          # infrastructure (simulated LLM)
    python loadtest/run_load_tests.py --mode real --users 1 10 --duration 60   # real end-to-end

For each replica count the stateless online services (gateway, retrieval,
generation, embedding) are scaled with `docker compose --scale`; then Locust
runs headless for every user level while `docker stats` is sampled for CPU and
memory per service. Results go to loadtest/results/<mode>/:
  summary.csv, locust CSVs per run, docker stats per run; plots via plot_results.py.

--mode mock recreates the generation service with LLM_PROVIDER=mock (fixed
~800 ms simulated LLM latency) so the infrastructure, not the external API's
rate limit, is measured. Report mock and real results separately.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import statistics
import subprocess
import threading
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
SCALED = ["gateway", "retrieval", "generation", "embedding"]
SCENARIOS = {1: "Baseline", 10: "Light", 25: "Moderate", 50: "High", 100: "Peak"}


def compose(*args: str, env: dict | None = None) -> None:
    cmd = ["docker", "compose", *args]
    print("$", " ".join(cmd))
    subprocess.run(cmd, cwd=ROOT, check=True, env={**os.environ, **(env or {})})


def scale(replicas: int, mode: str) -> None:
    env = {"LLM_PROVIDER": "mock"} if mode == "mock" else {}
    args = ["up", "-d", "--no-deps", "--force-recreate" if mode == "mock" else "--no-recreate"]
    for service in SCALED:
        args += ["--scale", f"{service}={replicas}"]
    compose(*args, *SCALED, env=env)


def wait_ready(api: str, replicas: int, timeout_s: int = 240) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        out = subprocess.run(
            ["docker", "compose", "ps", "--format", "json", *SCALED], cwd=ROOT, capture_output=True, text=True
        ).stdout
        rows = [json.loads(line) for line in out.splitlines() if line.strip().startswith("{")]
        healthy = sum(1 for r in rows if "healthy" in r.get("Status", "") and "unhealthy" not in r.get("Status", ""))
        if healthy >= replicas * len(SCALED):
            try:
                if httpx.post(f"{api}/query", json={"question": "warm up: motor insurance cover", "use_cache": False}, timeout=60).status_code == 200:
                    time.sleep(8)  # let nginx re-resolve DNS and see every replica
                    return
            except httpx.HTTPError:
                pass
        time.sleep(3)
    raise SystemExit(f"services not healthy after {timeout_s}s")


class StatsSampler(threading.Thread):
    """Samples `docker stats` for ragops containers every few seconds."""

    def __init__(self, interval: float = 3.0) -> None:
        super().__init__(daemon=True)
        self.interval = interval
        self.samples: list[dict] = []
        self._stop = threading.Event()

    def run(self) -> None:
        while not self._stop.is_set():
            out = subprocess.run(
                ["docker", "stats", "--no-stream", "--format", "{{json .}}"], capture_output=True, text=True
            ).stdout
            t = time.time()
            for line in out.splitlines():
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                name = row.get("Name", "")
                if not name.startswith("ragops-"):
                    continue
                service = re.sub(r"^ragops-(.+?)-\d+$", r"\1", name)
                self.samples.append(
                    {"t": t, "service": service, "container": name, "cpu_pct": _pct(row.get("CPUPerc")), "mem_mb": _mem(row.get("MemUsage"))}
                )
            self._stop.wait(self.interval)

    def stop(self) -> None:
        self._stop.set()

    def by_service(self) -> dict[str, dict[str, float]]:
        """Average total CPU% and memory (summed over replicas) per service."""
        result: dict[str, dict[str, float]] = {}
        for service in sorted({s["service"] for s in self.samples}):
            per_t: dict[float, list[dict]] = {}
            for s in self.samples:
                if s["service"] == service:
                    per_t.setdefault(round(s["t"]), []).append(s)
            cpu = [sum(x["cpu_pct"] for x in group) for group in per_t.values()]
            mem = [sum(x["mem_mb"] for x in group) for group in per_t.values()]
            result[service] = {"cpu_pct": round(statistics.mean(cpu), 1), "mem_mb": round(statistics.mean(mem), 1)}
        return result


def _pct(value: str | None) -> float:
    try:
        return float((value or "0").rstrip("%"))
    except ValueError:
        return 0.0


def _mem(value: str | None) -> float:
    match = re.match(r"([\d.]+)\s*([KMG]i?B)", value or "")
    if not match:
        return 0.0
    number, unit = float(match.group(1)), match.group(2)
    return number * {"KiB": 1 / 1024, "KB": 1 / 1000, "MiB": 1, "MB": 1, "GiB": 1024, "GB": 1000}.get(unit, 1)


def run_locust(api: str, users: int, duration: int, prefix: Path) -> dict:
    cmd = [
        "locust", "-f", str(ROOT / "loadtest" / "locustfile.py"), "--headless",
        "-u", str(users), "-r", str(min(users, 20)), "--run-time", f"{duration}s",
        "--host", api, "--csv", str(prefix), "--only-summary", "--stop-timeout", "30",
    ]
    print("$", " ".join(cmd))
    subprocess.run(cmd, cwd=ROOT, check=False)
    with open(f"{prefix}_stats.csv", newline="", encoding="utf-8") as fh:
        rows = {r["Name"]: r for r in csv.DictReader(fh)}
    agg = rows.get("Aggregated") or rows.get("/query")
    requests_n = int(agg["Request Count"])
    failures = int(agg["Failure Count"])
    return {
        "requests": requests_n,
        "failures": failures,
        "error_rate": round(failures / requests_n, 4) if requests_n else None,
        "rps": round(float(agg["Requests/s"]), 2),
        "avg_ms": round(float(agg["Average Response Time"]), 1),
        "p50_ms": float(agg["50%"]),
        "p95_ms": float(agg["95%"]),
        "p99_ms": float(agg["99%"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=["mock", "real"], required=True)
    parser.add_argument("--api", default="http://localhost:8080")
    parser.add_argument("--replicas", type=int, nargs="*", default=[1, 2, 4])
    parser.add_argument("--users", type=int, nargs="*", default=[1, 10, 25, 50, 100])
    parser.add_argument("--duration", type=int, default=90, help="seconds per run")
    args = parser.parse_args()

    out_dir = ROOT / "loadtest" / "results" / args.mode
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.csv"
    rows: list[dict] = []

    for replicas in args.replicas:
        scale(replicas, args.mode)
        wait_ready(args.api, replicas)
        for users in args.users:
            sampler = StatsSampler()
            sampler.start()
            result = run_locust(args.api, users, args.duration, out_dir / f"r{replicas}_u{users}")
            sampler.stop()
            sampler.join(timeout=10)
            resources = sampler.by_service()
            (out_dir / f"r{replicas}_u{users}_docker_stats.json").write_text(json.dumps(resources, indent=2))
            row = {"mode": args.mode, "replicas": replicas, "users": users, "scenario": SCENARIOS.get(users, ""), **result}
            for service in ["gateway", "retrieval", "generation", "embedding", "qdrant-1", "qdrant-2", "qdrant-3", "lb", "redis"]:
                row[f"cpu_{service}"] = resources.get(service, {}).get("cpu_pct")
                row[f"mem_{service}"] = resources.get(service, {}).get("mem_mb")
            rows.append(row)
            print(json.dumps(row))
            with summary_path.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)
            time.sleep(10)  # cool down between runs

    if args.mode == "mock":
        print("Restoring the real LLM provider for the generation service ...")
        compose("up", "-d", "--no-deps", "--force-recreate", "generation")
    print(f"done: {summary_path}\nnext: python loadtest/plot_results.py --mode {args.mode}")


if __name__ == "__main__":
    main()

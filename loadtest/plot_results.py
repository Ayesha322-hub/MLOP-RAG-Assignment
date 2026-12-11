"""Comparative graphs from loadtest/results/<mode>/summary.csv (actual measurements).

    python loadtest/plot_results.py --mode mock
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent


def _f(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["mock", "real"], required=True)
    args = parser.parse_args()
    folder = ROOT / "results" / args.mode
    with (folder / "summary.csv").open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    replicas = sorted({int(r["replicas"]) for r in rows})
    label = "simulated LLM" if args.mode == "mock" else "real LLM (Groq)"

    charts = [
        ("rps", "Throughput (requests/s)", "throughput.png"),
        ("avg_ms", "Average latency (ms)", "latency_avg.png"),
        ("p95_ms", "P95 latency (ms)", "latency_p95.png"),
        ("error_rate", "Error rate", "error_rate.png"),
    ]
    for key, ylabel, filename in charts:
        fig, ax = plt.subplots(figsize=(7, 4.2))
        for rep in replicas:
            points = sorted((int(r["users"]), _f(r[key])) for r in rows if int(r["replicas"]) == rep)
            ax.plot([p[0] for p in points], [p[1] for p in points], marker="o", label=f"{rep} replica(s)")
        ax.set_xlabel("Concurrent users")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{ylabel} vs load - {label}")
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(folder / filename, dpi=150)
        plt.close(fig)

    # CPU per service at the highest user level, per replica count
    peak = max(int(r["users"]) for r in rows)
    services = ["gateway", "retrieval", "generation", "embedding", "qdrant-1", "lb"]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    width = 0.8 / len(replicas)
    for i, rep in enumerate(replicas):
        row = next((r for r in rows if int(r["replicas"]) == rep and int(r["users"]) == peak), None)
        if not row:
            continue
        values = [_f(row.get(f"cpu_{s}")) or 0 for s in services]
        ax.bar([x + i * width for x in range(len(services))], values, width, label=f"{rep} replica(s)")
    ax.set_xticks([x + width * (len(replicas) - 1) / 2 for x in range(len(services))], services)
    ax.set_ylabel("CPU % (sum over replicas, 100% = 1 core)")
    ax.set_title(f"CPU per service at {peak} users - {label}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(folder / "cpu_per_service.png", dpi=150)
    print("graphs written to", folder)


if __name__ == "__main__":
    main()

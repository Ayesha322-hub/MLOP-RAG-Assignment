"""Runs the experiment matrix: chunk size, overlap, top-k and reranking.

    python eval/experiments.py                      # all configurations
    python eval/experiments.py --only base k10      # a subset
    python eval/experiments.py --limit 20           # fewer questions per config
    python eval/experiments.py --report-only        # just rebuild the comparison table/plots

One factor is changed at a time from the baseline (512 tokens, 10% overlap,
top-k 5, no reranking), which isolates the effect of each parameter while
keeping the number of LLM calls within free-tier rate limits.

For each configuration the script makes sure the matching Qdrant collection
exists (it asks the ingestion API to index data/raw with that chunk size and
overlap; OCR text is cached, so only chunking/embedding is repeated), then runs
run_eval.py. Results: eval/results/experiments.csv, experiments.md, plots.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"

CONFIGS = {
    "base":    {"chunk_size": 512,  "overlap_pct": 10, "top_k": 5,  "rerank": False},
    "c256":    {"chunk_size": 256,  "overlap_pct": 10, "top_k": 5,  "rerank": False},
    "c1024":   {"chunk_size": 1024, "overlap_pct": 10, "top_k": 5,  "rerank": False},
    "o0":      {"chunk_size": 512,  "overlap_pct": 0,  "top_k": 5,  "rerank": False},
    "o20":     {"chunk_size": 512,  "overlap_pct": 20, "top_k": 5,  "rerank": False},
    "k3":      {"chunk_size": 512,  "overlap_pct": 10, "top_k": 3,  "rerank": False},
    "k10":     {"chunk_size": 512,  "overlap_pct": 10, "top_k": 10, "rerank": False},
    "rerank":  {"chunk_size": 512,  "overlap_pct": 10, "top_k": 5,  "rerank": True},
}


def collection_for(cfg: dict) -> str:
    return f"policies_c{cfg['chunk_size']}_o{cfg['overlap_pct']}"


def ensure_indexed(ingest_api: str, cfg: dict) -> None:
    collection = collection_for(cfg)
    with httpx.Client(timeout=30) as client:
        info = client.get(f"{ingest_api}/collections/{collection}")
        if info.status_code == 200 and (info.json().get("points") or 0) > 0:
            print(f"  collection {collection} ready ({info.json()['points']} points)")
            return
        print(f"  indexing data/raw into {collection} ...")
        response = client.post(
            f"{ingest_api}/ingest/raw",
            json={"chunk_size": cfg["chunk_size"], "overlap_pct": cfg["overlap_pct"], "collection": collection},
        )
        response.raise_for_status()
        jobs = [j["job_id"] for j in response.json()["jobs"]]
        pending = set(jobs)
        while pending:
            time.sleep(3)
            for job_id in list(pending):
                status = client.get(f"{ingest_api}/jobs/{job_id}").json().get("status")
                if status in ("done", "skipped_duplicate", "failed"):
                    pending.discard(job_id)
                    print(f"    job {job_id}: {status}")
        print(f"  {collection}: {client.get(f'{ingest_api}/collections/{collection}').json()}")


def build_report() -> None:
    rows = []
    for name, cfg in CONFIGS.items():
        summary_file = RESULTS / f"exp_{name}" / "summary.json"
        if not summary_file.exists():
            continue
        s = json.loads(summary_file.read_text(encoding="utf-8"))
        rows.append(
            {
                "config": name,
                "chunk_size": cfg["chunk_size"],
                "overlap_pct": cfg["overlap_pct"],
                "top_k": cfg["top_k"],
                "rerank": cfg["rerank"],
                "faithfulness": s["ragas"]["faithfulness"],
                "answer_relevancy": s["ragas"]["answer_relevancy"],
                "context_precision": s["ragas"]["context_precision"],
                "context_recall": s["ragas"]["context_recall"],
                "answer_correctness": s["ragas"]["answer_correctness"],
                "correct_abstention": s["abstention"]["correct_abstention_rate"],
                "false_abstention": s["abstention"]["false_abstention_rate"],
                "avg_latency_s": s["latency_s"]["avg"],
                "p95_latency_s": s["latency_s"]["p95"],
                "avg_llm_ms": s["latency_s"]["avg_llm_ms"],
                "input_tokens": s["tokens"]["input"],
                "cost_usd": s["tokens"]["cost_usd"],
                "questions": s["questions"],
                "errors": s["errors"],
            }
        )
    if not rows:
        print("no experiment results yet")
        return
    with (RESULTS / "experiments.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    cols = ["config", "chunk_size", "overlap_pct", "top_k", "rerank", "faithfulness", "answer_relevancy",
            "context_precision", "context_recall", "answer_correctness", "correct_abstention", "avg_latency_s", "cost_usd"]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in rows:
        lines.append("| " + " | ".join("-" if row[c] is None else str(row[c]) for c in cols) + " |")
    (RESULTS / "experiments.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    _plots(rows)


def _plots(rows: list[dict]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [r["config"] for r in rows]
    metrics = ["faithfulness", "answer_relevancy", "context_precision", "context_recall", "answer_correctness"]
    fig, ax = plt.subplots(figsize=(11, 4.5))
    width = 0.16
    for i, metric in enumerate(metrics):
        values = [r[metric] or 0 for r in rows]
        ax.bar([x + i * width for x in range(len(rows))], values, width, label=metric.replace("_", " "))
    ax.set_xticks([x + 2 * width for x in range(len(rows))], names)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Ragas score")
    ax.set_title("RAG quality per configuration (measured)")
    ax.legend(ncol=5, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, -0.28))
    fig.tight_layout()
    fig.savefig(RESULTS / "experiments_quality.png", dpi=150)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for r in rows:
        ax.scatter(r["avg_latency_s"] or 0, r["answer_correctness"] or 0, s=60)
        ax.annotate(r["config"], ((r["avg_latency_s"] or 0), (r["answer_correctness"] or 0)), textcoords="offset points", xytext=(5, 4))
    ax.set_xlabel("Average end-to-end latency (s)")
    ax.set_ylabel("Answer correctness")
    ax.set_title("Quality vs latency trade-off")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS / "experiments_tradeoff.png", dpi=150)
    print("plots written to", RESULTS)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--api", default="http://localhost:8080")
    parser.add_argument("--ingest-api", default="http://localhost:8090")
    parser.add_argument("--only", nargs="*", help=f"subset of: {', '.join(CONFIGS)}")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--dataset", help="questions file (default: eval/dataset/eval_questions.json)")
    parser.add_argument("--skip-ragas", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()

    if not args.report_only:
        for name in args.only or list(CONFIGS):
            cfg = CONFIGS[name]
            print(f"\n=== {name}: {cfg}")
            ensure_indexed(args.ingest_api, cfg)
            cmd = [
                sys.executable, str(ROOT / "run_eval.py"),
                "--name", f"exp_{name}",
                "--api", args.api,
                "--collection", collection_for(cfg),
                "--top-k", str(cfg["top_k"]),
                "--rerank", str(cfg["rerank"]).lower(),
                "--meta", json.dumps(cfg),
            ]
            if args.limit:
                cmd += ["--limit", str(args.limit)]
            if args.dataset:
                cmd += ["--dataset", args.dataset]
            if args.skip_ragas:
                cmd.append("--skip-ragas")
            subprocess.run(cmd, check=True)
    build_report()


if __name__ == "__main__":
    main()

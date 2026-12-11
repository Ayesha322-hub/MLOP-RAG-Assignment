"""Automated RAG evaluation: query the running system, then score with Ragas.

    python eval/run_eval.py --name baseline
    python eval/run_eval.py --name k10 --top-k 10 --collection policies_c512_o10
    python eval/run_eval.py --name smoke --limit 10 --skip-ragas

Step 1  Every question goes through the real public API (POST /query) with the
        cache disabled, so latency is measured end to end (client side) and per
        stage (server-side timings returned by the gateway).
Step 2  Abstention is scored separately: unanswerable/irrelevant questions must
        abstain; answerable ones should not (false abstention rate).
Step 3  Ragas scores the answerable questions: answer relevancy, faithfulness,
        context precision, context recall and answer correctness, using an LLM
        judge (Groq) and the same open-source embedding model as the system.

Outputs (eval/results/<name>/): responses.jsonl, scores.csv, summary.json
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")  # no usage telemetry
ANSWERABLE = {"simple_factual", "complex_conditional", "cross_document", "exclusions_limitations"}
NOT_ANSWERABLE = {"unanswerable", "irrelevant"}


def percentile(values: list[float], q: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    k = (len(ordered) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo)


def load_env_file() -> None:
    """Read GROQ_API_KEY etc. from the project .env if not already set."""
    env = ROOT.parent / ".env"
    if not env.exists():
        return
    for line in env.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def query_all(args, questions: list[dict]) -> list[dict]:
    rows = []
    with httpx.Client(timeout=args.timeout) as client:
        for i, item in enumerate(questions, 1):
            body = {"question": item["question"], "use_cache": False, "include_contexts": True}
            if args.top_k:
                body["top_k"] = args.top_k
            if args.collection:
                body["collection"] = args.collection
            if args.rerank is not None:
                body["rerank"] = args.rerank
            start = time.perf_counter()
            status, data = None, {}
            for attempt in range(args.retries + 1):
                try:
                    response = client.post(f"{args.api}/query", json=body)
                    status, data = response.status_code, response.json()
                    if status != 503:
                        break
                except httpx.HTTPError as exc:
                    status, data = -1, {"error": repr(exc)}
                time.sleep(min(30, 5 * (attempt + 1)))  # back off (e.g. LLM rate limit)
            latency = time.perf_counter() - start
            row = {
                **item,
                "status": status,
                "client_latency_s": round(latency, 3),
                "answer": data.get("answer", data.get("message", "")),
                "abstained": bool(data.get("abstained", False)),
                "abstain_reason": data.get("abstain_reason"),
                "contexts": data.get("contexts") or [],
                "citations": data.get("citations") or [],
                "timings_ms": data.get("timings_ms") or {},
                "usage": data.get("usage") or {},
                "error": data.get("error"),
            }
            rows.append(row)
            flag = "ABSTAIN" if row["abstained"] else ("ERROR" if status != 200 else "ok")
            print(f"[{i:>2}/{len(questions)}] {flag:<7} {latency:5.2f}s  {item['id']}  {item['question'][:70]}")
            if args.delay:
                time.sleep(args.delay)
    return rows


def abstention_stats(rows: list[dict]) -> dict:
    ok = [r for r in rows if r["status"] == 200]
    neg = [r for r in ok if r["category"] in NOT_ANSWERABLE]
    pos = [r for r in ok if r["category"] in ANSWERABLE]
    by_cat = {}
    for cat in sorted({r["category"] for r in ok}):
        items = [r for r in ok if r["category"] == cat]
        by_cat[cat] = round(sum(r["abstained"] for r in items) / len(items), 3)
    return {
        "correct_abstention_rate": round(sum(r["abstained"] for r in neg) / len(neg), 3) if neg else None,
        "correct_abstention_unanswerable": _rate(ok, "unanswerable"),
        "correct_abstention_irrelevant": _rate(ok, "irrelevant"),
        "false_abstention_rate": round(sum(r["abstained"] for r in pos) / len(pos), 3) if pos else None,
        "abstention_rate_by_category": by_cat,
    }


def _rate(rows, category):
    items = [r for r in rows if r["category"] == category]
    return round(sum(r["abstained"] for r in items) / len(items), 3) if items else None


def ragas_scores(args, rows: list[dict]) -> list[dict]:
    """Ragas 0.2.x with a Groq judge and the system's own embedding model."""
    from langchain_community.embeddings import FastEmbedEmbeddings
    from langchain_groq import ChatGroq
    from ragas import EvaluationDataset, RunConfig, evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import (
        AnswerCorrectness,
        Faithfulness,
        LLMContextPrecisionWithReference,
        LLMContextRecall,
        ResponseRelevancy,
    )

    if not os.getenv("GROQ_API_KEY"):
        sys.exit("GROQ_API_KEY is not set (put it in .env); or use --skip-ragas")

    samples = [
        {
            "user_input": r["question"],
            "response": r["answer"],
            "retrieved_contexts": r["contexts"] or [""],
            "reference": r["reference_answer"],
        }
        for r in rows
    ]
    judge = LangchainLLMWrapper(ChatGroq(model=args.judge_model, temperature=0, max_retries=6))
    embeddings = LangchainEmbeddingsWrapper(FastEmbedEmbeddings(model_name="BAAI/bge-small-en-v1.5"))
    metrics = [
        ResponseRelevancy(),
        Faithfulness(),
        LLMContextPrecisionWithReference(),
        LLMContextRecall(),
        AnswerCorrectness(),
    ]
    result = evaluate(
        dataset=EvaluationDataset.from_list(samples),
        metrics=metrics,
        llm=judge,
        embeddings=embeddings,
        run_config=RunConfig(max_workers=args.judge_workers, max_retries=10, max_wait=60, timeout=240),
        show_progress=True,
        raise_exceptions=False,
    )
    frame = result.to_pandas()
    rename = {
        "answer_relevancy": "answer_relevancy",
        "faithfulness": "faithfulness",
        "llm_context_precision_with_reference": "context_precision",
        "context_recall": "context_recall",
        "answer_correctness": "answer_correctness",
    }
    out = []
    for row, (_, scored) in zip(rows, frame.iterrows()):
        out.append({"id": row["id"], **{new: _num(scored.get(old)) for old, new in rename.items()}})
    return out


def _num(value):
    try:
        value = float(value)
        return None if value != value else round(value, 4)  # NaN -> None
    except (TypeError, ValueError):
        return None


def mean_of(scores: list[dict], key: str):
    values = [s[key] for s in scores if s.get(key) is not None]
    return round(statistics.mean(values), 4) if values else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True, help="results folder name, e.g. baseline")
    parser.add_argument("--api", default="http://localhost:8080")
    parser.add_argument("--dataset", default=str(ROOT / "dataset" / "eval_questions.json"))
    parser.add_argument("--collection")
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--rerank", type=lambda v: v.lower() in ("1", "true", "yes"), default=None)
    parser.add_argument("--limit", type=int, help="evaluate only the first N questions (quick runs)")
    parser.add_argument("--delay", type=float, default=2.0, help="seconds between queries (LLM rate limits)")
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--skip-ragas", action="store_true")
    parser.add_argument("--judge-model", default=os.getenv("JUDGE_MODEL", "llama-3.3-70b-versatile"))
    parser.add_argument("--judge-workers", type=int, default=2)
    parser.add_argument("--meta", default="{}", help="JSON with config details stored in summary.json")
    args = parser.parse_args()
    load_env_file()

    dataset = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    questions = dataset["questions"][: args.limit] if args.limit else dataset["questions"]
    unfilled = [q["id"] for q in questions if q["category"] in ANSWERABLE and not q.get("reference_answer", "").strip()]
    if unfilled and not args.skip_ragas:
        sys.exit(
            f"{len(unfilled)} answerable questions have no reference_answer yet ({', '.join(unfilled[:8])}...).\n"
            "Fill them from the policy PDFs first (python eval/reference_worksheet.py helps), "
            "or run with --skip-ragas for latency/abstention only."
        )
    out_dir = ROOT / "results" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Querying {len(questions)} questions against {args.api} ...")
    rows = query_all(args, questions)
    with (out_dir / "responses.jsonl").open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    ok = [r for r in rows if r["status"] == 200]
    latencies = [r["client_latency_s"] for r in ok]
    llm_ms = [r["timings_ms"].get("llm_ms") for r in ok if r["timings_ms"].get("llm_ms")]
    retrieval_ms = [r["timings_ms"].get("retrieval_ms") for r in ok if r["timings_ms"].get("retrieval_ms")]

    scores: list[dict] = []
    answerable = [r for r in ok if r["category"] in ANSWERABLE]
    if not args.skip_ragas and answerable:
        print(f"Scoring {len(answerable)} answerable questions with Ragas (judge: {args.judge_model}) ...")
        scores = ragas_scores(args, answerable)
        import csv

        with (out_dir / "scores.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(scores[0].keys()))
            writer.writeheader()
            writer.writerows(scores)

    summary = {
        "name": args.name,
        "config": {"collection": args.collection, "top_k": args.top_k, "rerank": args.rerank, **json.loads(args.meta)},
        "questions": len(rows),
        "errors": len(rows) - len(ok),
        "ragas": {key: mean_of(scores, key) for key in ("faithfulness", "answer_relevancy", "context_precision", "context_recall", "answer_correctness")},
        "abstention": abstention_stats(rows),
        "latency_s": {
            "avg": round(statistics.mean(latencies), 3) if latencies else None,
            "p50": round(percentile(latencies, 0.5), 3) if latencies else None,
            "p95": round(percentile(latencies, 0.95), 3) if latencies else None,
            "avg_retrieval_ms": round(statistics.mean(retrieval_ms), 1) if retrieval_ms else None,
            "avg_llm_ms": round(statistics.mean(llm_ms), 1) if llm_ms else None,
        },
        "tokens": {
            "input": int(sum(r["usage"].get("input_tokens", 0) for r in ok)),
            "output": int(sum(r["usage"].get("output_tokens", 0) for r in ok)),
            "cost_usd": round(sum(r["usage"].get("cost_usd", 0.0) for r in ok), 6),
        },
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

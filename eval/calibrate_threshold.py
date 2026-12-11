"""Calibrates ABSTAIN_MIN_SCORE from measured retrieval scores (no LLM calls).

    python eval/calibrate_threshold.py
    python eval/calibrate_threshold.py --collection policies_c512_o10

The gateway abstains before calling the LLM when the best retrieved chunk is
less similar than ABSTAIN_MIN_SCORE. Similarity ranges depend on the embedding
model (BGE scores are compressed into a narrow band), so the threshold must be
measured, not guessed. This script sends every evaluation question to
POST /retrieve, compares the top score of answerable questions with that of
unanswerable/irrelevant ones, and suggests the threshold with the best balanced
accuracy while keeping false abstentions on answerable questions low.
Put the suggested value in .env (ABSTAIN_MIN_SCORE=...) and restart the gateway.
The LLM still abstains on its own when the retrieved context is insufficient.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent
ANSWERABLE = {"simple_factual", "complex_conditional", "cross_document", "exclusions_limitations"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--api", default="http://localhost:8080")
    parser.add_argument("--collection")
    parser.add_argument("--max-false-abstention", type=float, default=0.05)
    args = parser.parse_args()

    questions = json.loads((ROOT / "dataset" / "eval_questions.json").read_text(encoding="utf-8"))["questions"]
    scored = []
    with httpx.Client(timeout=60) as client:
        for q in questions:
            body = {"question": q["question"], "top_k": 1}
            if args.collection:
                body["collection"] = args.collection
            chunks = client.post(f"{args.api}/retrieve", json=body).json().get("chunks", [])
            top = chunks[0]["score"] if chunks else 0.0
            scored.append((q["category"], q["category"] in ANSWERABLE, top, q["question"]))
            print(f"{top:.3f}  {q['category']:<24} {q['question'][:70]}")

    pos = sorted(s for _, a, s, _ in scored if a)
    neg = sorted(s for _, a, s, _ in scored if not a)
    print(f"\nanswerable:   n={len(pos)} min={pos[0]:.3f} median={pos[len(pos)//2]:.3f} max={pos[-1]:.3f}")
    print(f"unanswerable: n={len(neg)} min={neg[0]:.3f} median={neg[len(neg)//2]:.3f} max={neg[-1]:.3f}")

    best = None
    for threshold in [x / 1000 for x in range(200, 951, 5)]:
        false_abstain = sum(s < threshold for s in pos) / len(pos)
        caught = sum(s < threshold for s in neg) / len(neg)
        if false_abstain > args.max_false_abstention:
            continue
        balanced = (caught + (1 - false_abstain)) / 2
        if best is None or balanced > best[1]:
            best = (threshold, balanced, false_abstain, caught)
    if best:
        t, bal, fa, caught = best
        print(f"\nsuggested ABSTAIN_MIN_SCORE={t:.3f}  (answerable wrongly blocked: {fa:.0%}, "
              f"unanswerable/irrelevant caught before the LLM: {caught:.0%}, balanced accuracy {bal:.2f})")
    else:
        print("\nno threshold keeps false abstentions below the limit; rely on LLM abstention (lower the threshold)")
    out = ROOT / "results" / "threshold_calibration.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"scores": scored, "suggested": best}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

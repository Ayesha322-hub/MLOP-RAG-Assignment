"""Quality gate: fail (exit 1) when evaluation scores drop below the thresholds
in eval/quality_gate.json. Used by CI to detect RAG quality regressions.

    python eval/check_regression.py eval/results/ci/summary.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

GATE = Path(__file__).resolve().parent / "quality_gate.json"


def main() -> None:
    summary = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    gate = json.loads(GATE.read_text(encoding="utf-8"))
    failures = []
    for metric, minimum in gate["ragas_min"].items():
        value = summary["ragas"].get(metric)
        if value is not None and value < minimum:
            failures.append(f"{metric} {value:.3f} < {minimum}")
    abstention = summary["abstention"].get("correct_abstention_rate")
    if abstention is not None and abstention < gate["correct_abstention_min"]:
        failures.append(f"correct_abstention_rate {abstention:.2f} < {gate['correct_abstention_min']}")
    p95 = summary["latency_s"].get("p95")
    if p95 is not None and p95 > gate["p95_latency_max_s"]:
        failures.append(f"p95 latency {p95:.2f}s > {gate['p95_latency_max_s']}s")
    if failures:
        print("QUALITY GATE FAILED:\n  " + "\n  ".join(failures))
        sys.exit(1)
    print("quality gate passed")


if __name__ == "__main__":
    main()

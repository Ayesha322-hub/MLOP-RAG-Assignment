"""Helpers for the evaluation dataset.

    python eval/reference_worksheet.py worksheet   # after ingestion: retrieved passages per question
    python eval/reference_worksheet.py export      # docs/EVALUATION_QUESTIONS.md + counts in README.md
    python eval/reference_worksheet.py check       # what is still missing in eval_questions.json

`worksheet` writes eval/dataset/reference_worksheet.md with the top passages (document, pages,
section, text) that the system retrieves for every answerable question. Read the passages and the
PDF pages, then write reference_answer, page and section into eval/dataset/eval_questions.json.
The passages are only a pointer to where the answer is: always confirm it in the PDF itself.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
DATASET = ROOT / "dataset" / "eval_questions.json"
ANSWERABLE = {"simple_factual", "complex_conditional", "cross_document", "exclusions_limitations"}
ORDER = ["simple_factual", "complex_conditional", "cross_document", "exclusions_limitations", "unanswerable", "irrelevant"]


def load() -> dict:
    return json.loads(DATASET.read_text(encoding="utf-8"))


def worksheet(args) -> None:
    data = load()
    lines = ["# Reference worksheet", "", "Top retrieved passages per answerable question. Confirm every answer in the PDF.", ""]
    with httpx.Client(timeout=60) as client:
        for q in data["questions"]:
            if q["category"] not in ANSWERABLE:
                continue
            resp = client.post(f"{args.api}/retrieve", json={"question": q["question"], "top_k": args.top_k})
            resp.raise_for_status()
            lines += [f"## {q['id']} ({q['category']}): {q['question']}", ""]
            for i, c in enumerate(resp.json().get("chunks", []), 1):
                pages = f"p.{c.get('page_start')}" + (f"-{c.get('page_end')}" if c.get("page_end") != c.get("page_start") else "")
                text = re.sub(r"\s+", " ", c.get("text", ""))
                lines += [f"{i}. **{c.get('doc_name')}**, {pages}, section: {c.get('section') or '-'} (score {c.get('score', 0):.3f})", "", f"   > {text}", ""]
            print(f"{q['id']} done")
    out = ROOT / "dataset" / "reference_worksheet.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {out}")


def check(_args=None) -> int:
    missing = []
    for q in load()["questions"]:
        if q["category"] in ANSWERABLE:
            if not q.get("reference_answer", "").strip():
                missing.append(f"{q['id']}: reference_answer")
            if not any(s.get("page") for s in q.get("sources", [])):
                missing.append(f"{q['id']}: source page")
    print("\n".join(missing) if missing else "dataset complete")
    return len(missing)


def export(_args=None) -> None:
    data = load()
    qs = data["questions"]
    md = ["# Evaluation questions and reference answers", "", f"Dataset: {data.get('snapshot', '')}", "",
          "| ID | Category | Question | Reference answer | Source |", "|---|---|---|---|---|"]
    for q in qs:
        src = "; ".join(f"{s['document']}" + (f", p.{s['page']}" if s.get("page") else "") + (f", {s['section']}" if s.get("section") else "") for s in q.get("sources", [])) or "-"
        cell = lambda v: (v or "_to fill_").replace("|", "\\|").replace("\n", " ")
        md.append(f"| {q['id']} | {q['category'].replace('_', ' ')} | {cell(q['question'])} | {cell(q['reference_answer'])} | {cell(src)} |")
    (REPO / "docs").mkdir(exist_ok=True)
    (REPO / "docs" / "EVALUATION_QUESTIONS.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    counts = {c: sum(q["category"] == c for q in qs) for c in ORDER}
    table = "| Category | Count |\n|---|---|\n" + "\n".join(f"| {c.replace('_', ' ')} | {n} |" for c, n in counts.items()) + f"\n| **total** | **{len(qs)}** |"
    readme = REPO / "README.md"
    text = readme.read_text(encoding="utf-8")
    text = re.sub(r"<!-- QUESTION_COUNTS -->.*?<!-- /QUESTION_COUNTS -->|<!-- QUESTION_COUNTS -->",
                  f"<!-- QUESTION_COUNTS -->\n{table}\n<!-- /QUESTION_COUNTS -->", text, flags=re.S)
    readme.write_text(text, encoding="utf-8")
    print("wrote docs/EVALUATION_QUESTIONS.md and updated README.md")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("worksheet")
    w.add_argument("--api", default="http://localhost:8080")
    w.add_argument("--top-k", type=int, default=6)
    sub.add_parser("export")
    sub.add_parser("check")
    args = parser.parse_args()
    if args.cmd == "worksheet":
        worksheet(args)
    elif args.cmd == "export":
        export()
    else:
        sys.exit(1 if check() else 0)


if __name__ == "__main__":
    main()

"""Apply the independent model-check verdicts to the review sheet.

Reads question_pool/verify_batch*.json (a second model pass that checked each
drafted question against the page image only) and updates
question_pool/questions_REVIEW.csv: final question, answer_span, evidence_type
and scan_quality, and `review` set to model-ok, model-edited or model-drop.
An author can later overwrite `review` with ok, edited or drop.

Run from the repository root:  python ocr_coverage/apply_verification.py
"""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

POOL = Path(__file__).resolve().parent / "question_pool"
SHEET = POOL / "questions_REVIEW.csv"


def main() -> None:
    verdicts = {}
    for path in sorted(POOL.glob("verify_batch*.json")):
        for v in json.loads(path.read_text(encoding="utf-8")):
            verdicts[v["qid"]] = v
    with open(SHEET, encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        fields, rows = reader.fieldnames, list(reader)
    counts = Counter()
    for r in rows:
        v = verdicts.get(r["qid"])
        if not v:
            continue
        verdict = v["verdict"].strip().lower()
        r["review"] = f"model-{verdict}"
        counts[verdict] += 1
        if verdict != "drop":
            for k in ("question", "answer_span", "evidence_type", "scan_quality"):
                if v.get(k):
                    r[k] = v[k]
        if v.get("reason"):
            r["notes"] = (r["notes"] + " | check: " + v["reason"]).strip(" |")
    with open(SHEET, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    missing = [r["qid"] for r in rows if r["qid"] not in verdicts]
    print(dict(counts), "| unchecked:", missing)


if __name__ == "__main__":
    main()

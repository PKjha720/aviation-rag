"""Merge the model-drafted, image-grounded question batches into one review sheet.

Reads question_pool/draft_batch*.json (questions drafted by a multimodal model from
page images only) and writes question_pool/questions_REVIEW.csv for the author to
check against the images. Fill the `review` column with ok, edited or drop;
eval_scanned_pool.py scores only rows marked ok or edited.

Run from the repository root:  python ocr_coverage/merge_drafts.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

POOL = Path(__file__).resolve().parent / "question_pool"
FIELDS = ["qid", "file", "page", "image", "question", "answer_span", "evidence_type", "scan_quality",
          "certainty", "written_by", "review", "notes"]


def main() -> None:
    rows = []
    for path in sorted(POOL.glob("draft_batch*.json")):
        rows += json.loads(path.read_text(encoding="utf-8"))
    rows.sort(key=lambda r: r["row"])
    out = []
    for r in rows:
        stem = Path(r["file"]).stem
        out.append({
            "qid": f"S{r['row']:03d}", "file": r["file"], "page": r["page"],
            "image": f"pages/{stem}_p{r['page']}.png",
            "question": r.get("question", ""), "answer_span": r.get("answer_span", ""),
            "evidence_type": r.get("evidence_type", ""), "scan_quality": r.get("scan_quality", ""),
            "certainty": r.get("certainty", ""), "written_by": "model draft from page image",
            "review": "", "notes": r.get("notes", ""),
        })
    with open(POOL / "questions_REVIEW.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(out)
    asked = [r for r in out if r["question"]]
    print(f"{len(out)} rows, {len(asked)} questions, "
          f"{sum(r['evidence_type'] == 'table' for r in asked)} table, "
          f"{sum(r['certainty'] == 'uncertain' for r in asked)} uncertain")


if __name__ == "__main__":
    main()

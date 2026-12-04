"""Sample scanned pages for the human-written question pool.

Draws a sample of the untexted, image-bearing pages, stratified by document
(capped per document so the two big tariff orders do not take everything),
renders each to a PNG you can read, and writes a CSV template to fill in.

Run from the repository root:  python ocr_coverage/sample_pages.py
Output: ocr_coverage/question_pool/pages/*.png and questions_TEMPLATE.csv
"""
from __future__ import annotations

import csv
import random
from collections import defaultdict
from pathlib import Path

import fitz

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
POOL = ROOT / "ocr_coverage" / "question_pool"

CAP = {"aic_2025_02_tariff_varanasi.pdf": 18, "aic_2025_13_tariff_port_blair.pdf": 18,
       "circular_aerodromes_2024_01_advisory.pdf": 8}
DEFAULT_CAP = 3
SEED = 7


def main() -> None:
    by_doc = defaultdict(list)
    for pdf in sorted(RAW.rglob("*.pdf")):
        with fitz.open(pdf) as d:
            for i, p in enumerate(d):
                if not p.get_text().strip() and p.get_images(full=True):
                    by_doc[pdf].append(i)
    rng = random.Random(SEED)
    picked = []
    for pdf, pages in by_doc.items():
        k = min(len(pages), CAP.get(pdf.name, DEFAULT_CAP))
        picked += [(pdf, i) for i in sorted(rng.sample(pages, k))]


    (POOL / "pages").mkdir(parents=True, exist_ok=True)
    rows = []
    for pdf, i in picked:
        png = f"{pdf.stem}_p{i + 1}.png"
        with fitz.open(pdf) as d:
            d[i].get_pixmap(dpi=110).save(POOL / "pages" / png)
        rows.append({"qid": "", "file": pdf.name, "page": i + 1, "image": f"pages/{png}",
                     "question": "", "answer_span": "", "evidence_type": "",
                     "scan_quality": "", "written_by": "", "notes": ""})
    with open(POOL / "questions_TEMPLATE.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} pages from {len({r['file'] for r in rows})} documents")


if __name__ == "__main__":
    main()

"""OCR accuracy without hand labels.

Takes pages that DO have a native text layer, renders them to images, OCRs
them with the same settings as ocr_pdfs.py, and compares against the native
text. Reports token recall: the share of native tokens (multiset) that the OCR
output also contains, separately for numeric tokens (fees, intervals, limits)
and for words. Native-text pages are cleaner than real scans, so this is an
upper bound on OCR quality for the scanned pages, and the write-up says so.

Sample: every texted page of the tariff AICs (the same kind of document as the
two big scanned tariff orders) plus SAMPLE_OTHER random texted pages from the
rest of the corpus (fixed seed).
Run from the repository root:  python ocr_coverage/ocr_accuracy.py
"""
from __future__ import annotations

import csv
import random
import re
from collections import Counter
from pathlib import Path

import fitz

from ocr_pdfs import DPI, RAW, OUT, tessdata  # same settings as the OCR run

SAMPLE_OTHER = 40
SEED = 13
TOKEN = re.compile(r"[A-Za-z]+|\d+(?:[.,]\d+)*")


def tokens(text: str) -> tuple[Counter, Counter]:
    toks = TOKEN.findall(text)
    nums = Counter(t.replace(",", "") for t in toks if t[0].isdigit())
    words = Counter(t.lower() for t in toks if t[0].isalpha() and len(t) > 1)
    return nums, words


def recall(ref: Counter, hyp: Counter) -> tuple[int, int]:
    return sum(min(c, hyp[t]) for t, c in ref.items()), sum(ref.values())


def main() -> None:
    td = tessdata()
    tariff, other = [], []
    for pdf in sorted(RAW.rglob("*.pdf")):
        with fitz.open(pdf) as d:
            for i, p in enumerate(d):
                if p.get_text().strip():
                    (tariff if "tariff" in pdf.name else other).append((pdf, i))
    random.Random(SEED).shuffle(other)
    sample = [("tariff", x) for x in tariff] + [("other", x) for x in other[:SAMPLE_OTHER]]

    rows = []
    for group, (pdf, i) in sample:
        with fitz.open(pdf) as d:
            page = d[i]
            native = page.get_text()
            pix = page.get_pixmap(dpi=DPI)
            pix.set_dpi(DPI, DPI)
            with fitz.open("pdf", pix.pdfocr_tobytes(language="eng", tessdata=td)) as o:
                ocr = o[0].get_text()
        n_ref, w_ref = tokens(native)
        n_hyp, w_hyp = tokens(ocr)
        nh, nt = recall(n_ref, n_hyp)
        wh, wt = recall(w_ref, w_hyp)
        rows.append({"group": group, "file": pdf.name, "page": i + 1,
                     "num_hit": nh, "num_total": nt, "word_hit": wh, "word_total": wt})
        print(rows[-1], flush=True)

    with open(OUT / "ocr_accuracy.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    lines = [f"OCR at {DPI} dpi on native-text pages (upper bound for real scans)"]
    for g in ("tariff", "other"):
        rs = [r for r in rows if r["group"] == g]
        if not rs:
            continue
        nh, nt = sum(r["num_hit"] for r in rs), sum(r["num_total"] for r in rs)
        wh, wt = sum(r["word_hit"] for r in rs), sum(r["word_total"] for r in rs)
        lines.append(f"{g}: {len(rs)} pages; numeric-token recall {nh}/{nt} = {nh / max(nt, 1):.3f}; "
                     f"word recall {wh}/{wt} = {wh / max(wt, 1):.3f}")
    (OUT / "ocr_accuracy_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

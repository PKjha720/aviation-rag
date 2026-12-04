"""Page-level coverage audit of the raw corpus.

For every page of every PDF under data/raw, record how many characters
PyMuPDF extracts from the text layer and how many images the page carries.
A page is "untexted" when its text layer yields fewer than MIN_CHARS
non-whitespace characters. Writes ocr_coverage/out/page_audit.csv and a
per-document summary to ocr_coverage/out/page_audit_summary.txt.

Run from the repository root:  python ocr_coverage/audit_pages.py
"""
from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

import fitz  # PyMuPDF

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "ocr_coverage" / "out"
MIN_CHARS = int(sys.argv[1]) if len(sys.argv) > 1 else 1


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for pdf in sorted(RAW.rglob("*.pdf")):
        with fitz.open(pdf) as doc:
            for i, page in enumerate(doc):
                text = page.get_text()
                n_chars = sum(1 for c in text if not c.isspace())
                rows.append({
                    "folder": pdf.parent.name,
                    "file": pdf.name,
                    "page": i + 1,
                    "chars": n_chars,
                    "images": len(page.get_images(full=True)),
                    "untexted": int(n_chars < MIN_CHARS),
                })

    with open(OUT / "page_audit.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    per_doc = defaultdict(lambda: [0, 0])
    for r in rows:
        per_doc[r["file"]][0] += 1
        per_doc[r["file"]][1] += r["untexted"]
    total = len(rows)
    untexted = sum(r["untexted"] for r in rows)
    lines = [
        f"Threshold: fewer than {MIN_CHARS} non-whitespace characters",
        f"Documents: {len(per_doc)}",
        f"Pages: {total}",
        f"Untexted pages: {untexted} ({100 * untexted / total:.1f}%)",
        f"Untexted pages that carry at least one image: "
        f"{sum(1 for r in rows if r['untexted'] and r['images'] > 0)}",
        f"Documents with no text at all: "
        f"{sum(1 for p, u in per_doc.values() if p == u)}",
        "",
        "Per document (pages, untexted, share), most untexted first:",
    ]
    for name, (p, u) in sorted(per_doc.items(), key=lambda kv: -kv[1][1]):
        if u:
            lines.append(f"  {name}: {p} pages, {u} untexted ({100 * u / p:.0f}%)")
    (OUT / "page_audit_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

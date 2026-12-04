"""Write OCR'd copies of every PDF that has untexted pages.

Pages that already have a text layer are copied unchanged. Each untexted page
is rendered at DPI and replaced by Tesseract's searchable-PDF output for that
image (image plus invisible text layer), so ingest.py can read it as is.

Output mirrors data/raw under ocr_coverage/ocr_raw/. Also writes
ocr_coverage/out/ocr_log.csv with per-page timing and recovered characters.

Run from the repository root:  python ocr_coverage/ocr_pdfs.py [DPI]
Needs Tesseract 5; set TESSDATA_PREFIX if it is not found automatically.
"""
from __future__ import annotations

import csv
import os
import sys
import time
from pathlib import Path

import fitz  # PyMuPDF

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
DST = ROOT / "ocr_coverage" / "ocr_raw"
OUT = ROOT / "ocr_coverage" / "out"
DPI = int(sys.argv[1]) if len(sys.argv) > 1 else 300
DEFAULT_TESSDATA = Path(r"C:\Program Files\Tesseract-OCR\tessdata")


def tessdata() -> str:
    env = os.environ.get("TESSDATA_PREFIX")
    if env:
        return env
    if DEFAULT_TESSDATA.exists():
        return str(DEFAULT_TESSDATA)
    sys.exit("Tesseract tessdata not found: install Tesseract or set TESSDATA_PREFIX")


def n_chars(text: str) -> int:
    return sum(1 for c in text if not c.isspace())


def main() -> None:
    td = tessdata()
    OUT.mkdir(parents=True, exist_ok=True)
    log_rows = []
    for pdf in sorted(RAW.rglob("*.pdf")):
        src = fitz.open(pdf)
        untexted = [i for i, p in enumerate(src) if n_chars(p.get_text()) == 0]
        if not untexted:
            src.close()
            continue
        out = fitz.open()
        for i, page in enumerate(src):
            if i not in untexted:
                out.insert_pdf(src, from_page=i, to_page=i)
                continue
            t0 = time.time()
            pix = page.get_pixmap(dpi=DPI)
            pix.set_dpi(DPI, DPI)  # so the OCR page keeps the original physical size
            ocr_pdf = fitz.open("pdf", pix.pdfocr_tobytes(language="eng", tessdata=td))
            out.insert_pdf(ocr_pdf)
            recovered = n_chars(ocr_pdf[0].get_text())
            ocr_pdf.close()
            log_rows.append({
                "file": pdf.name, "page": i + 1, "seconds": round(time.time() - t0, 2),
                "chars_recovered": recovered, "images": len(page.get_images(full=True)),
            })
            print(f"{pdf.name} p{i + 1}: {recovered} chars", flush=True)
        dst = DST / pdf.relative_to(RAW)
        dst.parent.mkdir(parents=True, exist_ok=True)
        out.save(dst, garbage=3, deflate=True)
        out.close()
        src.close()

    with open(OUT / "ocr_log.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(log_rows[0]))
        w.writeheader()
        w.writerows(log_rows)
    print(f"OCR'd {len(log_rows)} pages at {DPI} dpi")


if __name__ == "__main__":
    main()

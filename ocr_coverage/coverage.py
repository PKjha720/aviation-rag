"""Coverage before and after OCR, with the ingestion pipeline left unchanged.

For every document that has an OCR'd copy in ocr_coverage/ocr_raw, run
ingest.extract_text_from_pdf on the original and on the copy, chunk the result
exactly as ingest.py does, and count indexed pages, characters, validated
tables and chunks. As a diagnostic it also counts tables that PyMuPDF finds
on the OCR'd pages with the "text" strategy, which does not need ruling lines.

Writes ocr_coverage/out/coverage_by_doc.csv and coverage_summary.txt.
Run from the repository root:  python ocr_coverage/coverage.py
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import fitz

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ingest import _is_real_table, _table_to_markdown, chunk_table, chunk_text, extract_text_from_pdf  # noqa: E402

RAW = ROOT / "data" / "raw"
OCR = ROOT / "ocr_coverage" / "ocr_raw"
OUT = ROOT / "ocr_coverage" / "out"


def measure(pdf: Path) -> dict:
    pages = extract_text_from_pdf(pdf)
    chars = tables = chunks = table_chunks = 0
    for p in pages:
        for b in p["blocks"]:
            chars += len(b["text"])
            if b["is_table"]:
                tables += 1
                n = len(chunk_table(b["text"]))
                table_chunks += n
                chunks += n
            else:
                chunks += len(chunk_text(b["text"]))
    return {"pages_indexed": len(pages), "chars": chars, "tables": tables,
            "chunks": chunks, "table_chunks": table_chunks}


def text_strategy_tables(pdf: Path, pages: set[int]) -> int:
    n = 0
    with fitz.open(pdf) as doc:
        for i in pages:
            try:
                for t in doc[i].find_tables(strategy="text").tables:
                    md = _table_to_markdown(t.extract())
                    if md and _is_real_table(md):
                        n += 1
            except Exception:
                pass
    return n


def main() -> None:
    rows = []
    for ocr_pdf in sorted(OCR.rglob("*.pdf")):
        orig = RAW / ocr_pdf.relative_to(OCR)
        with fitz.open(orig) as d:
            total_pages = len(d)
            untexted = {i for i, p in enumerate(d) if not p.get_text().strip()}
        before, after = measure(orig), measure(ocr_pdf)
        row = {"file": orig.name, "pages": total_pages, "untexted": len(untexted)}
        row.update({f"before_{k}": v for k, v in before.items()})
        row.update({f"after_{k}": v for k, v in after.items()})
        row["ocr_pages_text_strategy_tables"] = text_strategy_tables(ocr_pdf, untexted)
        rows.append(row)
        print(row, flush=True)

    with open(OUT / "coverage_by_doc.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    def tot(k: str) -> int:
        return sum(r[k] for r in rows)

    lines = [
        f"Documents with untexted pages: {len(rows)}",
        f"Pages in them: {tot('pages')}, untexted: {tot('untexted')}",
        "",
        "                     before      after",
        f"pages indexed   {tot('before_pages_indexed'):>10} {tot('after_pages_indexed'):>10}",
        f"characters      {tot('before_chars'):>10} {tot('after_chars'):>10}",
        f"tables (default){tot('before_tables'):>10} {tot('after_tables'):>10}",
        f"chunks          {tot('before_chunks'):>10} {tot('after_chunks'):>10}",
        f"table chunks    {tot('before_table_chunks'):>10} {tot('after_table_chunks'):>10}",
        "",
        "Diagnostic: validated tables PyMuPDF finds on the OCR'd pages with "
        f"strategy='text': {tot('ocr_pages_text_strategy_tables')}",
    ]
    (OUT / "coverage_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

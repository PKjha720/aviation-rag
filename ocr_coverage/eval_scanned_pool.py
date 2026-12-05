"""Retrieval on the human-written scanned-page pool, before and after OCR.

Builds two indexes through the unmodified Arm A chunker and retrieval stack
(ablation/arms.py, ablation/run_retrieval.py, rag_engine.py):
  BASE: data/raw as it is (the paper's pipeline)
  OCR:  the same, with each PDF that has untexted pages replaced by its OCR'd
        copy from ocr_coverage/ocr_raw
and runs every question in question_pool/questions_HUMAN.csv through both,
in hybrid (full pipeline), dense and sparse modes, top 10.

Relevance, reported separately:
  span hit  a retrieved chunk contains the answer_span exactly, after
            lowercasing and dropping non-alphanumerics (ablation/judgments.normalize)
  page hit  a retrieved chunk comes from the gold file and page
Page hit minus span hit is the share where OCR reached the right page but the
answer text did not survive OCR intact.

Writes ocr_coverage/out/scanned_pool_results.csv and scanned_pool_summary.txt.
Run from the repository root:  python ocr_coverage/eval_scanned_pool.py
"""
from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "ablation")]

from arms import as_dicts, chunk_arm_a, list_pdfs  # noqa: E402
from judgments import normalize  # noqa: E402
from run_retrieval import build_index, engine_for  # noqa: E402

OCR_RAW = ROOT / "ocr_coverage" / "ocr_raw"
RAW = ROOT / "data" / "raw"
POOL = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "ocr_coverage" / "question_pool" / "questions_HUMAN.csv"
OUT = ROOT / "ocr_coverage" / "out"
MODES = ("hybrid", "dense", "sparse")
KS = (5, 10)


def corpus(use_ocr: bool) -> list[dict]:
    chunks = []
    for pdf in list_pdfs():
        alt = OCR_RAW / pdf.resolve().relative_to(RAW)
        chunks += chunk_arm_a(alt if use_ocr and alt.exists() else pdf)
    out = as_dicts(chunks)
    for i, c in enumerate(out):  # global order, as in ingest
        c["chunk_index"] = i
    return out


def load_pool() -> list[dict]:
    with open(POOL, encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["question"].strip() and r["answer_span"].strip()
                # review sheet: score only questions checked against the image
                # (ok/edited = author check, model-ok/model-edited = independent model check)
                and r.get("review", "ok").strip().lower() in ("ok", "edited", "model-ok", "model-edited")]
    if not rows:
        sys.exit(f"No filled questions in {POOL}")
    return rows


def wilson(h: int, n: int) -> str:
    if n == 0:
        return "n/a"
    z, p = 1.96, h / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return f"{p:.3f} [{c - m:.2f}, {c + m:.2f}]"


def main() -> None:
    pool = load_pool()
    results = []
    for name, use_ocr in (("BASE", False), ("OCR", True)):
        root = build_index(f"SCAN_{name}", corpus(use_ocr))
        eng = engine_for(root)
        for q in pool:
            gold = normalize(q["answer_span"])
            for mode in MODES:
                hits = eng.retrieve(q["question"], mode=mode, top_k=max(KS))
                for k in KS:
                    top = hits[:k]
                    results.append({
                        "index": name, "mode": mode, "k": k, "qid": q["qid"],
                        "evidence_type": q["evidence_type"].strip().lower(),
                        "scan_quality": q["scan_quality"].strip().lower(),
                        "span_hit": int(any(gold and gold in normalize(h.text) for h in top)),
                        "page_hit": int(any(h.source_file == q["file"] and int(h.page_number) == int(q["page"])
                                            for h in top)),
                        # strict: one chunk from the gold page that also contains the printed answer
                        "strict_hit": int(any(h.source_file == q["file"] and int(h.page_number) == int(q["page"])
                                              and gold and gold in normalize(h.text) for h in top)),
                    })
        del eng

    with open(OUT / "scanned_pool_results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)

    lines = [f"Scanned-page pool ({POOL.name}): {len(pool)} questions "
             "(rate [95% Wilson interval])", ""]
    for name in ("BASE", "OCR"):
        for mode in MODES:
            for k in KS:
                rs = [r for r in results if (r["index"], r["mode"], r["k"]) == (name, mode, k)]
                lines.append(f"{name:4} {mode:6} @{k:<2}  strict {wilson(sum(r['strict_hit'] for r in rs), len(rs))}"
                             f"   span-anywhere {wilson(sum(r['span_hit'] for r in rs), len(rs))}"
                             f"   page {wilson(sum(r['page_hit'] for r in rs), len(rs))}")
        lines.append("")
    lines.append("OCR index, hybrid @5, by stratum:")
    for field in ("evidence_type", "scan_quality"):
        for val in sorted({r[field] for r in results}):
            rs = [r for r in results if (r["index"], r["mode"], r["k"]) == ("OCR", "hybrid", 5) and r[field] == val]
            lines.append(f"  {field}={val:9} n={len(rs):3}  strict {wilson(sum(r['strict_hit'] for r in rs), len(rs))}"
                         f"   page {wilson(sum(r['page_hit'] for r in rs), len(rs))}")
    (OUT / "scanned_pool_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

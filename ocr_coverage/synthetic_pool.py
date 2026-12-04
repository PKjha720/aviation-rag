"""Index-derived (synthetic) question pool on the OCR'd scanned pages.

This is the conventional way to evaluate a RAG system: sample a chunk, have a
language model write a question it answers, and call the source chunk the gold
answer. It is run on the SAME scanned pages as the human pool
(question_pool/questions_TEMPLATE.csv), using the chunks the OCR'd index holds
for those pages and the unchanged prompts in evaluate_rag.py.

For each sampled page: pick one chunk of at least MIN_CHARS characters (fixed
seed), alternate the "numerical" and "direct_regulation" question types, and
generate one question. Then retrieve against the OCR index (same index as
eval_scanned_pool.py) and score:
  chunk hit  the gold chunk is in the top k (how such pools are normally scored)
  page hit   any retrieved chunk is from the gold page
Writes ocr_coverage/out/synthetic_pool.json and synthetic_pool_summary.txt.

Needs GROQ_API_KEY (read from ENV_FILE). Model name and run date are recorded,
because hosted models are retired (two of the original ones already were).
Run from the repository root:  python ocr_coverage/synthetic_pool.py
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import os
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "ablation"), str(ROOT / "ocr_coverage")]

from dotenv import load_dotenv  # noqa: E402
from groq import Groq  # noqa: E402

import evaluate_rag  # noqa: E402
from eval_scanned_pool import corpus, wilson  # noqa: E402
from run_retrieval import build_index, engine_for  # noqa: E402

ENV_FILE = os.environ.get("AVIATION_RAG_ENV", "C:/Users/prabh/Downloads/aviation-rag/.env")
MODEL = os.environ.get("SYNTH_MODEL", evaluate_rag.GROQ_MODEL)
TEMPLATE = ROOT / "ocr_coverage" / "question_pool" / "questions_TEMPLATE.csv"
OUT = ROOT / "ocr_coverage" / "out"
MIN_CHARS = 200
SEED = 7
KS = (5, 10)
TYPES = ["numerical", "direct_regulation"]


def main() -> None:
    load_dotenv(ENV_FILE)
    client = Groq(api_key=os.environ["GROQ_API_KEY"])
    evaluate_rag.GROQ_MODEL = MODEL

    with open(TEMPLATE, encoding="utf-8-sig") as f:
        pages = [(r["file"], int(r["page"])) for r in csv.DictReader(f)]
    chunks = corpus(use_ocr=True)
    by_page = defaultdict(list)
    for c in chunks:
        by_page[(c["source_file"], int(c["page_number"]))].append(c)

    rng = random.Random(SEED)
    pool = []
    for i, (file, page) in enumerate(pages):
        cands = [c for c in by_page.get((file, page), []) if len(c["text"]) >= MIN_CHARS]
        if not cands:
            continue
        chunk = rng.choice(cands)
        qtype = TYPES[i % len(TYPES)]
        q = evaluate_rag.generate_question_from_chunk(client, chunk, qtype, evaluate_rag.CATEGORIES[qtype])
        if not q:
            continue
        pool.append({"qid": f"Y{len(pool) + 1:03d}", "file": file, "page": page, "type": qtype,
                     "chunk_id": chunk["chunk_id"], "chunk_text": chunk["text"], "question": q})
        print(pool[-1]["qid"], file, page, "|", q, flush=True)

    root = build_index("SCAN_OCR", chunks)  # reuses the index eval_scanned_pool.py builds
    eng = engine_for(root)
    for item in pool:
        hits = eng.retrieve(item["question"], mode="hybrid", top_k=max(KS))
        for k in KS:
            item[f"chunk_hit@{k}"] = int(any(h.chunk_id == item["chunk_id"] for h in hits[:k]))
            item[f"page_hit@{k}"] = int(any(h.source_file == item["file"] and int(h.page_number) == item["page"]
                                            for h in hits[:k]))

    meta = {"model": MODEL, "run_date": dt.date.today().isoformat(), "seed": SEED, "n": len(pool)}
    (OUT / "synthetic_pool.json").write_text(json.dumps({"meta": meta, "pool": pool}, ensure_ascii=False, indent=1),
                                             encoding="utf-8")
    lines = [f"Synthetic (index-derived) pool on OCR'd scanned pages: n={len(pool)}, model {MODEL}, "
             f"run {meta['run_date']}. Hybrid retrieval, OCR index.", ""]
    for k in KS:
        lines.append(f"@{k}: chunk hit {wilson(sum(p[f'chunk_hit@{k}'] for p in pool), len(pool))}   "
                     f"page hit {wilson(sum(p[f'page_hit@{k}'] for p in pool), len(pool))}")
    (OUT / "synthetic_pool_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

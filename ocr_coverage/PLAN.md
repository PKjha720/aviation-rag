# OCR coverage experiment (branch exp/ocr-coverage, started 4 Dec 2026)

Goal: turn the paper's open limitation ("Running OCR on the 419 untexted pages would be the largest coverage gain available to us") into a new, measured result for SIGIR 2027 (Perspectives 4 Feb, Resource 11 Feb) or ACL 2027 via ARR (4 Jan, only if the ISEC workshop paper is not accepted on 8 Dec).

## Step 1: page audit (done, `audit_pages.py`)
- Reproduces the paper exactly: 419 of 1,969 pages untexted (21.3%), 4 documents with no text at all.
- 403 of the 419 carry an embedded image. The other 16 are blank or vector-only pages.
- 313 of the 419 come from two tariff orders (Varanasi 164, Port Blair 149). Next is the aerodromes advisory circular (42).
- Scan resolution is roughly 150 to 300 dpi (for example 1240x1753 px and 2481x3507 px on A4), which is workable for OCR.
- The samples in `out/samples/` show three kinds of page:
  - Clean scans with ruled financial tables (Varanasi p40, Table 17, O&M expenses).
  - Clean scans of prose with figures (aerodromes advisory p10, FATO dimensions).
  - Degraded scans of photocopies: Port Blair p90 is a skewed, low-contrast photocopy with a spiral binding visible.
  So OCR quality will vary by document, and that variation is itself a finding.

## Step 2: OCR (done, 4 Dec 2026, `ocr_pdfs.py`)
- Setup: Tesseract 5.4.0 (UB-Mannheim build) through PyMuPDF `pdfocr_tobytes`, English, 300 dpi.
- All 403 image-bearing untexted pages now have a text layer: 797,552 characters in about 17 minutes. The 16 image-less pages stay empty.

## Results so far (`out/coverage_summary.txt`, `out/ocr_accuracy_summary.txt`)
**Coverage, with the pipeline unchanged** (17 documents that had untexted pages):

| | Before OCR | After OCR |
|---|---|---|
| Pages indexed | 772 | 1,175 |
| Characters | 2.16M | 3.12M |
| Chunks | 6,207 | 8,967 (+2,760; about +26% on the 10,572-chunk index) |
| Validated tables | 56 | **56** |
| Table chunks | 85 | **85** |

- Page coverage across the corpus rises from 78.7% (1,550 of 1,969 pages) to 99.2% (1,953 of 1,969).
- **OCR recovers text but no table structure.** The default `find_tables` relies on ruling lines, which an OCR text layer does not have, so not one table on a scanned page becomes a table chunk. The tariff schedules are indexed again, but only as flattened prose, which is the failure mode the original paper started from.
- A page-coverage audit would now report 99%. A structural audit (tables) shows no change. That is the strongest argument for recommendation 1 (count structural units, not just pages).
- Diagnostic: the `strategy="text"` table finder fires on 376 of the 403 OCR'd pages, including all 7 pages of the prose-only ophthalmology circular. That rate is not credible table detection, so it cannot stand in without validation.

**OCR accuracy on pages that have a native text layer** (an upper bound, since real scans are worse):
- Tariff pages with at least 20 numbers: 216 of 380 numeric tokens recovered (57%).
- Other pages with at least 20 numbers: 721 of 1,165 (62%).
- Word recall: 0.84 on tariff pages, 0.97 elsewhere.
- Spot-checked failure modes:
  - The ₹ sign read as a digit ("₹ 645.29" became "1645.29", "₹ 97.61" became "7 97.61"), silently changing amounts.
  - Adjacent table cells merged ("186" and "191" became "186191").
  - Whole table columns dropped (medical circular p4, CAR-66 p158).
- Caveat: these are token-recall figures. Some misses are tokenisation artefacts (dates split differently), so report the spot-checked categories next to the rates.

## Step 3: measurements
1. **Coverage gain.** Pages, characters, validated tables and chunks added per document, before and after OCR. Report them alongside recall.
2. **OCR quality without hand labels.** Render pages that do have a native text layer from the same kind of document (the 3 texted Varanasi pages, the 14 texted Noida tariff pages, the CAR prose) to images, OCR them, and compute the character error rate against the native text, separately for digits and for letters. Digits matter most for fees and intervals.
3. **Retrieval on recovered content.** Use a question pool written from the page images of scanned pages, stratified by table and prose and by clean versus degraded scan, with the gold answer defined as a text span on the page.
   - Before OCR, recall on this pool is 0 by construction.
   - After OCR, report Recall@5 and Recall@10, the table/prose split and the clean/degraded split, plus an error analysis of misses caused by OCR (misread numerals and broken table rows).
4. **Coverage-adjusted recall.** Collection-level recall equals recall on the indexed content times the share of answerable content that is indexed. Show how this changes the headline number. This is the main argument of the Perspectives paper.

## Question pool: who writes it
The current pools were written and reviewed by language models. For this experiment, **you** should write or at least check about 40 to 60 questions from the page images, about 30 minutes for 20 questions. A `sample_pages.py` script will pick the pages and produce a CSV template with the columns `page, question, answer_span, evidence_type, scan_quality`. Model-written questions can be added as a separate pool, labelled as such, never merged with yours.

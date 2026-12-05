# Writing the scanned-page question pool (you, by hand)

This pool is the part of the experiment that must come from a person. Reviewers will ask who wrote the questions, and "a human, from the page images" is the answer that makes this paper stronger than the earlier, model-reviewed pools.

## What to do
1. Open `questions_TEMPLATE.csv` in Excel and save a copy as `questions_HUMAN.csv`.
2. For each row, open the PNG named in `image` (it is in `pages/`). Write **one** question that a real user of these regulations might ask and that this page answers.
   - Write the question the way a person would ask it. Do **not** copy the page's wording: use "black box", not "flight data recorder". The dense retriever exists for exactly this kind of paraphrase.
3. `answer_span`: copy the exact words or number **as printed on the page**, as short as possible, for example `14.82` or `Once in a year`. Type what you see in the image, not what OCR produced.
4. `evidence_type`: `table` if the answer sits in a table, otherwise `prose`.
5. `scan_quality`: `clean`, or `degraded` if the page is skewed, faded, a photocopy of a photocopy, or hard to read.
6. `written_by`: your initials. `qid`: S001, S002, and so on.
7. Skip a page (leave `question` empty and write why in `notes`) if it has no answerable content, such as a cover, a signature page or a blank page.

## How many
- Aim for **40 or more** questions, with at least 15 `table` and 15 `prose`.
- About 20 questions take roughly 30 minutes.
- Two sittings of 30 minutes each before 20 January leave time for the SIGIR Perspectives abstract (28 Jan).

## What happens next
For each question I will report:
- **Span hit:** a retrieved chunk contains the exact `answer_span`. This is the strict measure.
- **Page hit:** a retrieved chunk comes from the right page, even if OCR garbled the answer.
- **Miss caused by OCR:** the gap between those two, which tells us how often OCR found the right page but corrupted the number (for example "₹ 97.61" read as "7 97.61").

Before OCR every one of these questions is a guaranteed miss, because none of these pages is in the index. That difference is the coverage-adjusted recall argument.

## Update (5 Dec 2026): a model-drafted pool is ready for you to REVIEW

`questions_REVIEW.csv` has 65 questions, one per page, drafted by an AI model from the page images only (it never saw the OCR text). Two pages were skipped because they are barcode-only back covers. Your job is to **check, not write**. That takes roughly 15 minutes per 20 questions.

For each row, open the PNG in `image` and fill the `review` column:
- `ok`: the question makes sense, the page answers it, and `answer_span` is exactly what is printed.
- `edited`: you fixed the question or the span. Edit them in place.
- `drop`: it is wrong or unanswerable.

**Check these first:**
- **S055 is marked `uncertain`:** the dash in "0.5-1m" may be a hyphen or an en dash.
- **S007 and S008:** "30%" appears several times on each page. Narrow the span to something unique, or drop the row.
- **S006:** "AAI and FIA" appears in several rows of that table. Narrow it or drop it.

Only rows marked `ok` or `edited` are scored. The paper reports this pool as "drafted by a multimodal model from page images and verified by an author". Never call it human-written.

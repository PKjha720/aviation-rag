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

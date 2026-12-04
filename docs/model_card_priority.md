# Model card – Ticket priority baseline (TF-IDF + logistic regression)

**Version:** 1.0 · 2026-12-04 · AI/ML track Day 10 lab · code `src/ai_lab/priority/`
**Rebuild:** `uv run python -m ai_lab.priority.train` (seed 42 → same split, same model, same numbers)

## Purpose
Predict a support ticket's priority (`critical`, `high`, `medium`, `low`) from its text.
It is a **classic ML baseline** to compare later with LLM classification. It suggests a priority;
an agent decides. Not for automatic escalation or paging.

## Data
- `data/tickets.csv`: **1,200 synthetic tickets** made from templates by `ai_lab.priority.data`
  (seeded). No instructor dataset was provided, so this replaces it.
- Classes (imbalanced like a real desk): medium 439 · low 333 · high 316 · critical 112 (9 %).
- Built-in difficulty: a few phrases appear under two neighbouring priorities (e.g. "The X is not
  working." is high or medium) and **~8 % of labels were flipped** to a neighbour (label noise).
- No personal data.

## Method
- Stratified split 75 / 25 (900 train / 300 test), seed 42 – split **before** any fitting.
- One `Pipeline`: `TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)` →
  `LogisticRegression(C=5, class_weight="balanced")`. Because TF-IDF is a pipeline step it is
  fitted on training text only, also inside every CV fold – no leakage.
- 5-fold stratified cross-validation on the training set; the test set is used once.
- Main metric: **macro F1** (every priority counts equally; accuracy would hide the rare
  critical class). Critical **recall** is watched separately – missing a critical ticket is the
  costly error.

## Results
| Measure | Value |
| --- | --- |
| CV macro F1 (train, 5 folds) | 0.820 ± 0.034 |
| Test macro F1 | 0.770 |
| Test accuracy | 0.793 |

| Class | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| critical | 0.882 | **0.536** | 0.667 | 28 |
| high | 0.741 | 0.759 | 0.750 | 79 |
| medium | 0.750 | 0.845 | 0.795 | 110 |
| low | 0.897 | 0.843 | 0.870 | 83 |

Confusion matrix (rows = true, columns = predicted; critical, high, medium, low):
`[[15, 12, 1, 0], [2, 60, 17, 0], [0, 9, 93, 8], [0, 0, 13, 70]]` – errors are almost all
between **neighbouring** priorities; low is never predicted as critical or the other way round.

## Error analysis (first 20 misclassified test tickets, `reports/priority/misclassified_20.csv`)
| Pattern | Count | Example | What it means |
| --- | --- | --- | --- |
| Same wording under two priorities | 10 | "How do I fix the error message in the website?" (low ↔ medium); "The X is not working for anyone in the office." (critical → high) | Text alone cannot decide; model confidence is low (0.47–0.77) |
| Label noise | 10 | "Please create a new account for the database." labelled medium, predicted low (0.93) | The model is right, the label is wrong; confidence high (0.80–0.98) |
| Urgency words ignored | (inside the above) | "… Asap please." still predicted low | Openers/closers like "Asap", "Urgent:" are used for all priorities, so they carry no signal |

Biggest weakness: **critical recall 0.54** – 12 of 28 critical tickets were predicted high, mostly
"not working for anyone in the office" (shared with high).

## Limits
- Trained on synthetic template text: real tickets are longer, messier and multilingual. Numbers
  here are **not** an estimate of real-world performance.
- Bag of words: no understanding of "how many users" or business impact beyond the words seen.
- Labels contain noise, so test scores are a lower bound of what a perfect model could reach.
- Small test set (28 critical tickets): per-class numbers can move by several points between seeds.

## Next steps
1. Re-label the noisy examples (10 of 20 errors are label mistakes).
2. Raise critical recall: lower the decision threshold for critical or add features such as
   "number of users affected".
3. Compare with an LLM classifier on the same split (later in the track).

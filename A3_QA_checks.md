# A3 — QA checks (DeBERTa-v3-base experiment, Nour Alfarraj)

These four checks were run before any model training, to verify the data and the
pipeline logic itself are correct — independent of how well the trained model
performs. None of them measure model accuracy.

## 1. Split fingerprint check

**What:** Every `data/*.jsonl` split file used for training is hashed (SHA-256) and
compared against the hashes the team published in `validation_report.json`.

**Why:** To guarantee training happens on the exact same data the team agreed on,
not a locally modified or corrupted copy.

**Where:** `verify_split_fingerprints()`, notebook section "1.5) Verify split
fingerprints before training" — runs automatically before every training run and
stops with an error on any mismatch.

**Result:** All five splits (train, val, test_en_iid, test_en_heldout, test_ar)
matched the team's published hashes.

## 2. Sub-word label alignment check

**What:** Confirmed that only the first sub-word token of each word carries a real
BIO label; every other position (continuation sub-words, history turns, `[CLS]`/
`[SEP]`, and padding) is masked with `-100` so it is excluded from the loss.

**Why:** This is the exact labeling rule the project design requires (loss only on
the current turn's words); getting it wrong would silently corrupt training without
any visible error.

**Where:** Verified on a real example during tokenizer/input-builder development
(see `step2_*`/`step3_*`) and re-checked inside `build_examples()` in the notebook.

**Result:** Correct on the inspected examples — first sub-word labeled, everything
else `-100`.

## 3. Oracle assembler test

**What:** Fed the **gold** BIO tags (not model predictions) directly into the
backend-lite assembler (`interpret_turn` / `OrderState`) and checked whether the
operations and final order state it produces match the gold operations and gold
final order exactly.

**Why:** This isolates the rule-based assembly logic from model performance — if
the assembler were wrong, even a perfect model's predictions would turn into wrong
orders. This has to be verified on gold tags first.

**Result:** 100% match between assembler output and gold operations/final order,
checked across a training sample, val, both English test sets, and test_ar.

## 4. Input length / truncation check

**What:** Measured the tokenized input length (DeBERTa-v3-base tokenizer, full
conversation history + current turn) across all four splits used in this
experiment.

**Result:**

| Split | Mean length | 95th pct. | Max length |
|---|---|---|---|
| train | 58.1 | 117 | 231 |
| val | 58.0 | 117 | 212 |
| test_en_iid | 57.8 | 116 | 194 |
| test_en_heldout | 65.0 | 130 | 196 |

All well under the 512-token max length, so the oldest-history-first truncation
policy was never triggered for any example in this run.

---

**What this does *not* show:** these checks confirm the data and the rule-based
assembly logic are correct. They say nothing about how accurately the trained
model itself predicts tags — that is covered separately in the Section 3.3 results
(span F1, operation EM, final-order EM, ask rate, silent-error rate).

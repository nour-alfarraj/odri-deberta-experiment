# DeBERTa-v3-base Embeddings Experiment

**Individual contribution to a team capstone project.** This repo contains
only my own part of a group project (Samsung Innovation Campus AI capstone,
"Odri" — a conversational restaurant-ordering system built by a 6-person
team). The team project is not reproduced here; this is my personal
experiment within it, shared standalone for my portfolio.

**My role in the team project**: preliminary dataset generation, quality
assurance and evaluation support, and DeBERTa-v3-base tokenizer/
input-embedding experiments.

**What this experiment does**: a from-scratch TensorFlow Transformer
encoder (multi-head self-attention, pre-norm, token-classification head)
run three times with only the input embeddings changed, to measure whether
pretrained DeBERTa-v3-base embeddings help the encoder generalize better
than a random embedding of the same shape.

## What's in this folder

- **`odri_deberta_embeddings_experiment.ipynb`** — the full notebook: data
  loading, a rule-based backend-lite assembler (used only to score
  predictions, verified separately against gold tags), the DeBERTa-v3-base
  tokenizer and embedding extraction, the from-scratch encoder, training,
  metrics, and the final experiment driver. Runs on Kaggle or Colab with a
  GPU.
- **`results.csv` / `results.json`** — final metrics for all 3 embedding
  modes (`random`, `pretrained_frozen`, `pretrained_trainable`) × 3 seeds
  (42, 7, 13), evaluated on val, test_en_iid and test_en_heldout.
- **`A3_QA_checks.md`** — four pipeline sanity checks done before training
  (dataset fingerprint check, label-alignment check, an oracle test of the
  assembler against gold tags, and input-length/truncation stats). These
  check the data and the rule-based scoring logic, not model accuracy.
- **`Nour_my_sections_only.docx`** — just the Final Report sections/content
  I personally wrote (2.2, 3.1, 3.3, 3.5, plus one added sentence each in
  1.2 and 4.1), split out so it's easy to merge into the shared report
  without touching anyone else's sections.
- **`Full_Report_Reference_Copy.docx`** — a full standalone copy of the
  Final Report template with my sections filled in and the general sections
  included for context, for my own reference.

## Summary of what was done

- Trained the same encoder (d_model=256, 4 layers, 4 heads) three times per
  seed, changing only the input embeddings: random init, frozen
  DeBERTa-v3-base embeddings, and trainable DeBERTa-v3-base embeddings.
- Verified the rule-based scoring assembler reproduces gold operations and
  the gold final order exactly when given gold tags (100% match on a
  training sample, val, both English test sets, and the Arabic test set),
  before trusting it to score any model predictions.
- Ran the full 3-mode × 3-seed comparison and report results as mean ± std
  across seeds. On val/test_en_iid all three modes score similarly well
  (near-saturated, as expected from templated synthetic data). On
  test_en_heldout (unseen phrasing), both DeBERTa-based embeddings
  generalize noticeably better than random init (higher span F1 and
  operation exact match); the frozen variant gets close to the same benefit
  as the trainable one while updating only ~3.5M parameters instead of
  ~101.9M.
- Pulled 5 concrete failure examples from test_en_heldout with the best
  single run (`pretrained_trainable`, seed 7) to see *how* the model fails,
  not just the aggregate numbers. Most failures are confusions between
  semantically close actions (e.g. INC vs ADD, RESET_MODIFIERS vs REMOVE)
  or single-token span-boundary mistakes. Most of these errors happen at
  confidence above the 0.5 ask-threshold, meaning the system would apply
  the wrong operation silently rather than asking the customer to clarify
  — this matches the known finding that confidence is over-confident on
  held-out phrasing, and motivates recalibrating the threshold before
  deployment.

## Known limits

- All numbers above are on templated synthetic data; val/test_en_iid are
  near-saturated for this reason. test_en_heldout performance is modest for
  all three embedding modes — expected given unseen phrasing, not specific
  to one embedding choice.
- No pretrained encoder/decoder blocks are reused anywhere; only the
  DeBERTa-v3-base input-embedding matrix is reused, per the team's
  no-shared-encoder agreement.

## Still open (not missing -- waiting on the rest of the app)

My role also covers QA of the integrated app. That's a later task, once the
full app (frontend + backend + inference service) is built and ready to
test together.

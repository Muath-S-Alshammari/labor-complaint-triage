# labor-complaint-triage

Arabic labor-complaint triage: predicts a complaint's category and urgency.
A public re-implementation inspired by an internship project at HRSD. It uses synthetic data only and is not an official HRSD system.

## Status

Work in progress.

Done:
- v1 leakage audit: 72.17% of v1 test rows also appear in v1 train (results/audit_v1.json), so v1 scores are not trustworthy.
- Frozen, human-reviewed test set v1 (data/test/test_v1.csv). Its hash is checked before every training build.
- Training data v2: 881 rows after dedup and removal of near copies of test rows (results/train_build.json).
- Tests for the split, freeze, build and raw-data checks (`uv run pytest`).
- TF-IDF + Logistic Regression baseline (results/baseline_tfidf_lr.json).
- AraBERT fine-tuning (results/arabert.json).
- Results section below, generated from results/*.json by scripts/results_table.py.

Next: FastAPI service, Streamlit demo.

## Results

<!-- results:start -->
Test macro-F1.

| Model | Category | Urgency |
|---|---|---|
| Majority-class dummy | 0.067 | 0.190 |
| TF-IDF + LR | 0.895 | 0.727 |
| AraBERT (mean ± std over 3 seeds) | 0.930 ± 0.027 | 0.855 ± 0.019 |

Test macro-F1 by subset. The AraBERT columns are one model per target, the seed with the best validation macro-F1 (category: seed 43, urgency: seed 44), not the 3-seed mean.

| Subset | n | Category TF-IDF + LR | Category AraBERT (selected) | Urgency TF-IDF + LR | Urgency AraBERT (selected) |
|---|---|---|---|---|---|
| style: msa | 36 | 0.805 | 0.849 | 0.705 | 0.858 |
| style: saudi_colloquial | 144 | 0.917 | 0.929 | 0.720 | 0.854 |
| hard (hard = 1) | 37 | 0.823 | 0.869 | 0.788 | 0.885 |

How to read these numbers:

- All data, train and test, is synthetic (LLM-generated).
- The test set has 200 rows drafted with an LLM. Every label was reviewed by a human, the file is frozen with a SHA-256 hash, and it was checked for near duplicates against train.
- AraBERT trains on 748 rows and holds out 133 for validation (early stopping and seed selection). TF-IDF + LR trains on all 881 rows (C chosen by cross-validation).
- The test set was scored more than once during development. Baseline: the C grid was widened and lowercasing was added. AraBERT: max_epochs was raised from 6 to 10. Both changes came from cross-validation or validation scores, not test scores. Only the final runs are stored.
- Style non_native (n 17) and code_mixed (n 3) are too small to score (groups under 30 rows get no macro-F1).

Reproduce:

```
uv run python scripts/run_baseline.py                  # -> results/baseline_tfidf_lr.json
uv run --group train python scripts/train_arabert.py   # -> results/arabert.json
uv run python scripts/results_table.py                 # -> this section of README.md
```
<!-- results:end -->

## Setup

```
uv sync
uv run pytest
uv run ruff check .
```

## v1 audit

The v1 data comes from the internship notebook; see [notebooks/README.md](notebooks/README.md).

```
uv run python scripts/extract_seed_v1.py       # notebook -> data/raw/seed_v1.csv
uv run python scripts/audit_v1.py              # exact train/test overlap -> results/audit_v1.json
uv run python scripts/near_dup_check.py        # near duplicates across splits -> results/near_dup_check.json
```

## Test set v1

Labels follow [docs/labeling_guide.md](docs/labeling_guide.md). The reviewed test set is frozen once and never edited by hand:

```
uv run python scripts/freeze_test.py           # data/review/test_v1_reviewed.csv -> data/test/test_v1.csv + .sha256
```

## Training data v2

Seed set (seed_v1): 382 complaints generated with ChatGPT and Gemini during the internship, curated and labeled by me (data/raw/seed_v1.csv; with urgency added in data/raw/seed_v1_labeled.csv). Plus 500 new complaints (data/raw/generated_v2.csv). No v1 template rows.

```
uv run python scripts/build_train.py           # dedup, drop near copies of test rows -> data/processed/train.csv, results/train_build.json
uv run python scripts/spotcheck_summary.py     # data/review/train_spotcheck_v2.csv -> results/train_spotcheck.json
```

Spot-check of 50 random train rows (sample seed 7): 50 agreed, 0 disagreed, 100.0% agreement (results/train_spotcheck.json). One of the agreed rows was later relabeled under a new boundary rule; see DECISIONS.md.

## Limitations

All data, train and test, is LLM-generated, so results reflect synthetic text. Real complaints may score lower.

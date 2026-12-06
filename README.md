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

Next: baselines, AraBERT fine-tuning, FastAPI service, Streamlit demo.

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

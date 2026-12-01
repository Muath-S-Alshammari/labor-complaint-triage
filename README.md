# labor-complaint-triage

Arabic labor-complaint triage: predicts a complaint's category and urgency.
A public re-implementation inspired by an internship project at HRSD. It uses synthetic data only and is not an official HRSD system.

## Setup

```
uv sync
uv run pytest
uv run ruff check .
```

## v1 audit

```
uv run python scripts/extract_handwritten.py   # notebook -> data/raw/handwritten_v1.csv
uv run python scripts/audit_v1.py              # exact train/test overlap -> results/audit_v1.json
uv run python scripts/near_dup_check.py        # near duplicates across splits -> results/near_dup_check.json
```

## Test set v1

Labels follow [docs/labeling_guide.md](docs/labeling_guide.md). The reviewed test set is frozen once and never edited by hand:

```
uv run python scripts/freeze_test.py           # data/review/test_v1_reviewed.csv -> data/test/test_v1.csv + .sha256
```

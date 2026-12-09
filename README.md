# labor-complaint-triage

[![CI](https://github.com/Muath-S-Alshammari/labor-complaint-triage/actions/workflows/ci.yml/badge.svg)](https://github.com/Muath-S-Alshammari/labor-complaint-triage/actions/workflows/ci.yml)

[Live demo](https://huggingface.co/spaces/Muath-S-Alshammari/labor-complaint-triage-demo) on Hugging Face Spaces.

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
- Selective prediction: low-confidence AraBERT predictions go to human review (results/selective.json).
- Results section below, generated from results/*.json by scripts/results_table.py.
- FastAPI service for the AraBERT models (see Run the API).
- GitHub Actions CI: ruff and pytest on every push to main and every pull request.
- Both AraBERT models published on the Hugging Face Hub with generated model cards.
- Docker image for the API, built and tested in CI (see Docker).
- Live demo: Gradio app on a Hugging Face Space, models on CPU, no login or quota (see Demo).
- Rule-based safety escalation next to the models: safety terms force human review (results/safety.json, see Safety escalation).

## Results

The selected AraBERT models are on the Hugging Face Hub: [category](https://huggingface.co/Muath-S-Alshammari/labor-complaint-triage-arabert-category) and [urgency](https://huggingface.co/Muath-S-Alshammari/labor-complaint-triage-arabert-urgency).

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

Selective prediction with the selected AraBERT models. A complaint goes to human review when its max softmax probability is below the threshold. The threshold was set on validation at 95% target accuracy, then applied once to the test set. Validation also chose the saved seed, so the threshold may be slightly optimistic.

| Target | Threshold | Test coverage | Accepted accuracy | Accepted macro-F1 | Sent to review | AURC | ECE (15 bins) |
|---|---|---|---|---|---|---|---|
| category | 0.7437 | 85.0% | 0.959 | 0.959 | 30 | 0.029 | 0.071 |
| urgency | 0.9649 | 57.0% | 0.947 | 0.947 | 86 | 0.049 | 0.068 |

Test accuracy on the most confident rows at fixed coverage.

| Coverage | Category | Urgency |
|---|---|---|
| 100% | 0.910 | 0.865 |
| 90% | 0.956 | 0.900 |
| 80% | 0.963 | 0.919 |
| 70% | 0.979 | 0.950 |
| 60% | 0.983 | 0.950 |
| 50% | 0.990 | 0.940 |

Urgency: 0 of 60 true عاجل test rows were auto-accepted with a wrong label.

Safety escalation. A frozen term list (version v1, sha256 77ae9d0608e6) sends a complaint to human review when it matches. It never changes a model label. Before = thresholds only; after = thresholds or a safety term.

| Test | Before | After |
|---|---|---|
| Urgency coverage | 57.0% | 52.5% |
| Urgency accepted accuracy | 0.947 | 0.943 |
| True عاجل auto-accepted with wrong urgency | 0 | 0 |
| Auto-routed (both targets) | 50.0% | 46.0% |
| Auto-routed accuracy (both labels right) | 0.910 | 0.902 |
| True عاجل auto-routed with a wrong label | 0 | 0 |

Flagged: 12 of 200 test rows (6.0%; by true urgency عاجل 12 of 60, متوسط 0 of 80, عادي 0 of 60) and 24 of 881 training rows (2.7%; عاجل 21 of 160, متوسط 3 of 395, عادي 0 of 326).

How to read these numbers:

- All data, train and test, is synthetic (LLM-generated).
- The test set has 200 rows drafted with an LLM. Every label was reviewed by a human, the file is frozen with a SHA-256 hash, and it was checked for near duplicates against train.
- AraBERT trains on 748 rows and holds out 133 for validation (early stopping and seed selection). TF-IDF + LR trains on all 881 rows (C chosen by cross-validation).
- The test set was scored more than once during development. Baseline: the C grid was widened and lowercasing was added. AraBERT: max_epochs was raised from 6 to 10. Both changes came from cross-validation or validation scores, not test scores. Only the final runs are stored.
- Style non_native (n 17) and code_mixed (n 3) are too small to score (groups under 30 rows get no macro-F1).

Reproduce:

```
uv run python scripts/run_baseline.py                         # -> results/baseline_tfidf_lr.json
uv run --group train python scripts/train_arabert.py          # -> results/arabert.json
uv run --group train python scripts/selective_prediction.py   # -> results/selective.json
uv run --group train python scripts/safety_eval.py            # -> results/safety.json
uv run python scripts/results_table.py                        # -> this section of README.md
```
<!-- results:end -->

## Setup

```
uv sync
uv run pytest
uv run ruff check .
```

## Run the API

Needs the trained models in models/ (or set MODELS_DIR) and results/selective.json for the review thresholds. CATEGORY_MODEL and URGENCY_MODEL override each model with a local folder or a Hugging Face Hub repo id.

```
uv run --group serve uvicorn complaint_triage.api:create_default_app --factory
```

The serve group installs CPU-only PyTorch. `--group train` also works and runs on the GPU if there is one; the two groups cannot share one environment, so uv reinstalls torch when you switch.

POST /predict with `{"text": "..."}` returns category and urgency, each with label, confidence and needs_review, plus the overall needs_review, safety_signals (concept names, never the matched text) and review_reasons (low_confidence_category, low_confidence_urgency, safety_<concept>). GET /health shows the device, models and thresholds. Open http://127.0.0.1:8000/docs for the Swagger UI.

```
uv run --group serve python scripts/smoke_api.py   # loads the real models, posts 3 sample complaints
```

## Safety escalation

The models are frozen; this rule sits next to them. src/complaint_triage/safety.py lists Arabic terms for six concepts: harassment, assault, threat, injury, fire or gas, and self-harm. A complaint that contains one of them goes to human review, even when both models are confident. The rule only adds a review reason. It never changes a model label and never auto-accepts a complaint the thresholds sent to review. The API returns the matched concept names, and the demo names them in Arabic in its review banner.

The terms come from the عاجل rubric and boundary table in docs/labeling_guide.md, plus common Saudi colloquial forms of the same concepts. Threat and self-harm are not named in the guide; they fall under its "risk to safety". The list was written without looking at any test or training rows. It was then frozen: tests/test_safety.py pins its version and SHA-256, and the list was evaluated once afterwards (scripts/safety_eval.py, results/safety.json). Matching runs on normalized text with whole-word boundaries and allows attached particles (و، ف، ب، ل، ال), so إضراب does not match ضرب. Known over-flag: a threat of dismissal (يهددنا بالفصل) counts as a threat.

## Docker

The image serves the API on CPU. Both models are downloaded from the Hugging Face Hub at build time, pinned to a commit hash in the Dockerfile, so the container needs no network at runtime.

```
docker build -t complaint-triage .
docker run --rm -p 8000:8000 complaint-triage
```

CI builds the image on every pull request that touches it, runs it without network access, and checks /health, one /predict call and the 2000-character limit (.github/workflows/docker.yml). The image is not pushed to any registry.

## Demo

The [live demo](https://huggingface.co/spaces/Muath-S-Alshammari/labor-complaint-triage-demo) is a Gradio app (demo/app.py) on a Hugging Face Space with ZeroGPU hardware. It loads both models from the Hub at the same commits the Dockerfile pins, and marks a prediction for human review with the thresholds from results/selective.json and the safety terms, the same rules as the API. It does not store or log the complaint text.

Inference runs on the Space's CPU in float32, not on the ZeroGPU GPU. ZeroGPU charges each GPU call to the visitor's daily quota, and a visitor who is not logged in ran out after two or three classifications. On CPU no quota is used, so anyone can try it without an account. The app still imports the `spaces` package, which sends the startup report that ZeroGPU hardware waits for; it defines no `@spaces.GPU` function. If a prediction fails, the page shows a short Arabic message instead of an error.

Run it locally with the models in models/ (without MODELS_DIR it downloads them from the Hub):

```
MODELS_DIR=models uv run --group serve --group demo python demo/app.py
```

Publish it to the Space in one commit. The script uploads only the files the app needs and refuses to upload if the app's model commits differ from the Dockerfile's or the Gradio version differs from uv.lock:

```
uv run --group serve python scripts/push_space.py --dry-run   # print the file list and README; upload nothing
uv run --group serve python scripts/push_space.py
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

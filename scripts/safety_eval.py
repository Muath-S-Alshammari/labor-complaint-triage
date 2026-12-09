"""Evaluate the rule-based safety escalation next to the AraBERT models; write results/safety.json.

Runs the saved models on the frozen test set once (inference only) through the same triage()
as the API. The training set is used only for the rule's flag rate; no model runs on it.

Needs the train dependency group: uv run --group train python scripts/safety_eval.py
"""

import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

from complaint_triage.baseline import read_verified_csv
from complaint_triage.labels import URGENCIES
from complaint_triage.predictor import AraBERTPredictor
from complaint_triage.routing import TARGETS, triage
from complaint_triage.safety import (
    SAFETY_TERMS,
    SAFETY_TERMS_VERSION,
    find_safety_signals,
    terms_sha256,
)

ROOT = Path(__file__).resolve().parent.parent
TEST_CSV = ROOT / "data" / "test" / "test_v1.csv"
TEST_SHA = ROOT / "data" / "test" / "test_v1.sha256"
TRAIN_CSV = ROOT / "data" / "processed" / "train.csv"
SELECTIVE_JSON = ROOT / "results" / "selective.json"
MODELS_DIR = ROOT / "models"
OUT_JSON = ROOT / "results" / "safety.json"
URGENT = "عاجل"


def summarize(auto: np.ndarray, correct: np.ndarray, urgent: np.ndarray) -> dict:
    return {
        "auto_rows": int(auto.sum()),
        "coverage": float(auto.mean()),
        "accepted_accuracy": float(correct[auto].mean()),
        "urgent_auto_wrong": int((urgent & auto & ~correct).sum()),
    }


def flag_counts(flagged: np.ndarray, urgency: np.ndarray) -> dict:
    return {
        "rows": int(flagged.size),
        "flagged_rows": int(flagged.sum()),
        "flagged_rate": float(flagged.mean()),
        "rows_by_true_urgency": {u: int((urgency == u).sum()) for u in URGENCIES},
        "flagged_by_true_urgency": {u: int((flagged & (urgency == u)).sum()) for u in URGENCIES},
    }


def main() -> None:
    try:
        test, test_sha = read_verified_csv(TEST_CSV, TEST_SHA)
    except ValueError as e:
        raise SystemExit(str(e)) from None
    selective = json.loads(SELECTIVE_JSON.read_text(encoding="utf-8"))
    if selective["test_sha256"] != test_sha:
        raise SystemExit("test set differs from the one the review thresholds were set on")
    with TRAIN_CSV.open(encoding="utf-8", newline="") as f:
        train = list(csv.DictReader(f))

    # AraBERTPredictor reads results/selective.json relative to the working directory.
    os.chdir(ROOT)
    predictor = AraBERTPredictor(
        {t: (MODELS_DIR / f"arabert_{t}").as_posix() for t in TARGETS}
    )
    # The only place the test set is scored; the term list and thresholds are already fixed.
    results = [
        triage(r["text"], predictor.predict_proba(r["text"]), predictor.thresholds) for r in test
    ]

    y_urg = np.array([r["urgency"] for r in test])
    urgent = y_urg == URGENT
    ok = {
        t: np.array([res.decisions[t].label == r[t] for res, r in zip(results, test, strict=True)])
        for t in TARGETS
    }
    low = {t: np.array([res.decisions[t].needs_review for res in results]) for t in TARGETS}
    flagged = np.array([bool(res.safety_signals) for res in results])
    any_low = low["category"] | low["urgency"]
    needs_review = np.array([res.needs_review for res in results])
    if not np.array_equal(needs_review, any_low | flagged):
        raise SystemExit("triage() needs_review is not low confidence OR safety signal")
    both_ok = ok["category"] & ok["urgency"]

    test_out = flag_counts(flagged, y_urg)
    test_out["flagged_by_concept"] = {
        c: sum(c in res.safety_signals for res in results) for c in SAFETY_TERMS
    }
    test_out["urgency"] = {
        "before": summarize(~low["urgency"], ok["urgency"], urgent),
        "after": summarize(~low["urgency"] & ~flagged, ok["urgency"], urgent),
    }
    test_out["overall"] = {
        "before": summarize(~any_low, both_ok, urgent),
        "after": summarize(~needs_review, both_ok, urgent),
    }

    train_flagged = np.array([bool(find_safety_signals(r["text"])) for r in train])
    train_out = flag_counts(train_flagged, np.array([r["urgency"] for r in train]))

    result = {
        "rule": (
            "a complaint goes to human review if either model's confidence is below its threshold"
            " or the text matches a safety term; the rule never changes a model label and never"
            " accepts a row the thresholds sent to review"
        ),
        "term_list": {
            "version": SAFETY_TERMS_VERSION,
            "sha256": terms_sha256(),
            "sha256_of": "compact UTF-8 JSON of {version, terms}",
            "source": (
                "docs/labeling_guide.md (عاجل rubric and boundary table) plus Saudi colloquial"
                " forms of the same concepts; frozen before this evaluation"
            ),
            "terms_per_concept": {c: len(terms) for c, terms in SAFETY_TERMS.items()},
        },
        "thresholds": predictor.thresholds,
        "device": predictor.device,
        "precision": (
            "float32, one text at a time as in the API; results/selective.json used padded"
            " batches, so a borderline confidence can differ slightly and the 'before' numbers"
            " may not match it exactly"
        ),
        "notes": {
            "urgency": (
                "auto = urgency confidence >= threshold, and after the rule also no safety"
                " signal; accuracy and urgent_auto_wrong use the urgency label"
            ),
            "overall": (
                "auto = needs_review is false (before: thresholds only; after: thresholds or"
                " safety signal); correct = both labels right; urgent_auto_wrong counts true"
                " عاجل rows auto-routed with either label wrong"
            ),
            "train": "flag rate of the rule alone on the training set; no model is run",
        },
        "test_sha256": test_sha,
        "test": test_out,
        "train": {"source": TRAIN_CSV.relative_to(ROOT).as_posix(), **train_out},
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(
        f"term list {SAFETY_TERMS_VERSION} {terms_sha256()[:12]}  test flagged"
        f" {test_out['flagged_rows']}/{test_out['rows']}  train flagged"
        f" {train_out['flagged_rows']}/{train_out['rows']}"
    )
    for name in ("urgency", "overall"):
        for when in ("before", "after"):
            s = test_out[name][when]
            print(
                f"{name:<8} {when:<6} coverage {s['coverage']:.3f}  accepted acc"
                f" {s['accepted_accuracy']:.3f}  urgent auto wrong {s['urgent_auto_wrong']}"
            )
    print(f"wrote {OUT_JSON.relative_to(ROOT)}")


if __name__ == "__main__":
    # The Windows console defaults to cp1252, which cannot encode Arabic.
    sys.stdout.reconfigure(encoding="utf-8")
    main()

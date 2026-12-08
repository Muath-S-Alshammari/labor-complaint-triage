"""Selective prediction for the saved AraBERT models; write results/selective.json.

Needs the train dependency group: uv run --group train python scripts/selective_prediction.py
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from complaint_triage.arabert_data import stratified_split
from complaint_triage.baseline import read_verified_csv
from complaint_triage.labels import CATEGORIES, URGENCIES
from complaint_triage.selective import (
    accuracy_at_coverage,
    aurc,
    choose_threshold,
    expected_calibration_error,
)

ROOT = Path(__file__).resolve().parent.parent
TEST_CSV = ROOT / "data" / "test" / "test_v1.csv"
TEST_SHA = ROOT / "data" / "test" / "test_v1.sha256"
TRAIN_CSV = ROOT / "data" / "processed" / "train.csv"
ARABERT_JSON = ROOT / "results" / "arabert.json"
MODELS_DIR = ROOT / "models"
OUT_JSON = ROOT / "results" / "selective.json"
TARGETS = {"category": CATEGORIES, "urgency": URGENCIES}

TARGET_ACCURACY = 0.95
COVERAGES = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5)
ECE_BINS = 15
URGENT = "عاجل"
BATCH_SIZE = 64


def predict(model, tokenizer, texts: list[str], max_length: int) -> tuple[list[str], np.ndarray]:
    """(predicted labels, max softmax probability) per text."""
    probs = []
    with torch.inference_mode():
        for i in range(0, len(texts), BATCH_SIZE):
            enc = tokenizer(
                texts[i : i + BATCH_SIZE],
                truncation=True,
                max_length=max_length,
                padding=True,
                return_tensors="pt",
            ).to(model.device)
            probs.append(model(**enc).logits.double().softmax(dim=-1).cpu().numpy())
    p = np.concatenate(probs)
    return [model.config.id2label[int(i)] for i in p.argmax(axis=1)], p.max(axis=1)


def evaluate_target(
    target: str,
    labels: tuple[str, ...],
    train: list[dict],
    test: list[dict],
    hparams: dict,
    expected_val_rows: int,
    device: str,
) -> dict:
    _, val = stratified_split(train, target, hparams["val_size"], hparams["split_seed"])
    if len(val) != expected_val_rows:
        raise SystemExit(f"{target}: rebuilt {len(val)} validation rows, training used {expected_val_rows}")

    model_dir = MODELS_DIR / f"arabert_{target}"
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    # Same reason as in train_arabert.py: no Hub kernels.
    model = AutoModelForSequenceClassification.from_pretrained(model_dir, use_kernels=False)
    model.to(device).eval()
    if set(model.config.id2label.values()) != set(labels):
        raise SystemExit(f"{model_dir} labels {model.config.id2label} do not match {labels}")

    val_pred, val_conf = predict(model, tokenizer, [r["text"] for r in val], hparams["max_length"])
    val_ok = np.array([p == r[target] for p, r in zip(val_pred, val, strict=True)])
    threshold = choose_threshold(val_conf, val_ok, TARGET_ACCURACY)
    val_accepted = val_conf >= threshold

    # The only place the test set is scored; the threshold is already fixed.
    y_test = [r[target] for r in test]
    test_pred, test_conf = predict(model, tokenizer, [r["text"] for r in test], hparams["max_length"])
    test_ok = np.array([p == y for p, y in zip(test_pred, y_test, strict=True)])
    accepted = test_conf >= threshold
    acc_idx = np.flatnonzero(accepted)

    at_coverage = []
    for c in COVERAGES:
        k, acc = accuracy_at_coverage(test_conf, test_ok, c)
        at_coverage.append({"coverage": c, "rows": k, "accuracy": acc})

    test_out = {
        "accepted_rows": int(accepted.sum()),
        "review_rows": int((~accepted).sum()),
        "coverage": float(accepted.mean()),
        "accepted_accuracy": float(test_ok[accepted].mean()),
        "accepted_macro_f1": float(
            f1_score(
                [y_test[i] for i in acc_idx],
                [test_pred[i] for i in acc_idx],
                average="macro",
                zero_division=0,
            )
        ),
        "accuracy_at_coverage": at_coverage,
        "aurc": aurc(test_conf, test_ok),
        "ece": expected_calibration_error(test_conf, test_ok, ECE_BINS),
    }
    if target == "urgency":
        urgent = np.array([y == URGENT for y in y_test])
        test_out["urgent_rows"] = int(urgent.sum())
        test_out["urgent_accepted_wrong"] = int((urgent & accepted & ~test_ok).sum())

    return {
        "model_path": model_dir.relative_to(ROOT).as_posix(),
        "threshold": threshold,
        "val_rows": len(val),
        "val": {
            "accepted_rows": int(val_accepted.sum()),
            "coverage": float(val_accepted.mean()),
            "accepted_accuracy": float(val_ok[val_accepted].mean()),
        },
        "test": test_out,
    }


def main() -> None:
    try:
        test, test_sha = read_verified_csv(TEST_CSV, TEST_SHA)
    except ValueError as e:
        raise SystemExit(str(e)) from None
    with TRAIN_CSV.open(encoding="utf-8", newline="") as f:
        train = list(csv.DictReader(f))
    arabert = json.loads(ARABERT_JSON.read_text(encoding="utf-8"))
    if arabert["test_sha256"] != test_sha:
        raise SystemExit("test set differs from the one the AraBERT models were scored on")
    if arabert["train_rows"] != len(train):
        raise SystemExit(f"train.csv has {len(train)} rows, training used {arabert['train_rows']}")

    hparams = arabert["hyperparameters"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    targets = {
        t: evaluate_target(
            t, labels, train, test, hparams, arabert["targets"][t]["val_rows"], device
        )
        for t, labels in TARGETS.items()
    }

    result = {
        "confidence": "max softmax probability",
        "threshold_rule": (
            "lowest validation confidence t such that validation rows with confidence >= t"
            " reach target_accuracy; then applied once to the test set"
        ),
        "target_accuracy": TARGET_ACCURACY,
        "threshold_note": (
            "Validation also chose the saved seed for each model, so the threshold may be"
            " slightly optimistic."
        ),
        "validation_split": {
            "source": TRAIN_CSV.relative_to(ROOT).as_posix(),
            "val_size": hparams["val_size"],
            "split_seed": hparams["split_seed"],
        },
        "max_length": hparams["max_length"],
        "accepted_macro_f1_note": "macro over labels present in the accepted rows",
        "accuracy_at_coverage_note": (
            "the round(coverage * n) most confident rows; ties at the cut count at their mean"
            " correctness"
        ),
        "aurc_note": "risk = error rate; step-function area over coverage",
        "ece_bins": ECE_BINS,
        "ece_binning": "equal-width (lo, hi] over [0, 1], top-label confidence",
        "device": device,
        "precision": (
            "float32; the test scores in results/arabert.json came from bf16 autocast, so a few"
            " borderline predictions differ"
        ),
        "test_rows": len(test),
        "test_sha256": test_sha,
        "targets": targets,
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    for target, r in targets.items():
        t = r["test"]
        print(
            f"{target:<9} threshold {r['threshold']:.4f}  coverage {t['coverage']:.3f}"
            f"  accepted acc {t['accepted_accuracy']:.3f}  review {t['review_rows']}"
        )
    print(f"wrote {OUT_JSON.relative_to(ROOT)}")


if __name__ == "__main__":
    # The Windows console defaults to cp1252, which cannot encode Arabic.
    sys.stdout.reconfigure(encoding="utf-8")
    main()

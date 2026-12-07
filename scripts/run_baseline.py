"""Train and evaluate the TF-IDF + logistic regression baseline; write results/baseline_tfidf_lr.json."""

import csv
import json
import sys
from pathlib import Path

import joblib
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from complaint_triage.baseline import (
    SEED,
    macro_f1_by_group,
    make_pipeline,
    read_verified_csv,
)
from complaint_triage.labels import CATEGORIES, URGENCIES

ROOT = Path(__file__).resolve().parent.parent
TEST_CSV = ROOT / "data" / "test" / "test_v1.csv"
TEST_SHA = ROOT / "data" / "test" / "test_v1.sha256"
TRAIN_CSV = ROOT / "data" / "processed" / "train.csv"
MODELS_DIR = ROOT / "models"
OUT_JSON = ROOT / "results" / "baseline_tfidf_lr.json"
TARGETS = {"category": CATEGORIES, "urgency": URGENCIES}
C_GRID = [0.1, 0.3, 1, 3, 10, 30, 100, 300]


def evaluate_target(
    target: str, labels: tuple[str, ...], train: list[dict], test: list[dict]
) -> dict:
    x_train = [r["text"] for r in train]
    y_train = [r[target] for r in train]
    x_test = [r["text"] for r in test]
    y_test = [r[target] for r in test]

    dummy = DummyClassifier(strategy="most_frequent").fit(x_train, y_train)
    dummy_f1 = f1_score(y_test, dummy.predict(x_test), average="macro", zero_division=0)

    search = GridSearchCV(
        make_pipeline(C=1.0),
        {"clf__C": C_GRID},
        scoring="f1_macro",
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED),
    )
    search.fit(x_train, y_train)
    model = search.best_estimator_
    joblib.dump(model, MODELS_DIR / f"baseline_{target}.joblib")

    # The only place the test set is scored.
    y_pred = model.predict(x_test).tolist()

    hard = [i for i, r in enumerate(test) if r["hard"] == "1"]
    hard_f1 = f1_score(
        [y_test[i] for i in hard], [y_pred[i] for i in hard], average="macro", zero_division=0
    )
    best = search.best_index_
    return {
        "dummy_test_macro_f1": float(dummy_f1),
        "best_C": search.best_params_["clf__C"],
        "cv_macro_f1_mean": float(search.cv_results_["mean_test_score"][best]),
        "cv_macro_f1_std": float(search.cv_results_["std_test_score"][best]),
        "test_macro_f1": float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
        "test_accuracy": float(accuracy_score(y_test, y_pred)),
        "classification_report": classification_report(
            y_test, y_pred, labels=list(labels), output_dict=True, zero_division=0
        ),
        "confusion_matrix": {
            "labels": list(labels),
            "matrix": confusion_matrix(y_test, y_pred, labels=list(labels)).tolist(),
        },
        "style_macro_f1": macro_f1_by_group(y_test, y_pred, [r["style"] for r in test]),
        "hard_subset": {"n": len(hard), "macro_f1": float(hard_f1)},
    }


def main() -> None:
    try:
        test, test_sha = read_verified_csv(TEST_CSV, TEST_SHA)
    except ValueError as e:
        raise SystemExit(str(e)) from None
    with TRAIN_CSV.open(encoding="utf-8", newline="") as f:
        train = list(csv.DictReader(f))

    MODELS_DIR.mkdir(exist_ok=True)
    result = {
        "train_rows": len(train),
        "test_rows": len(test),
        "test_sha256": test_sha,
        "random_seed": SEED,
        "sklearn_version": sklearn.__version__,
        "c_grid": C_GRID,
        "targets": {t: evaluate_target(t, labels, train, test) for t, labels in TARGETS.items()},
    }

    OUT_JSON.parent.mkdir(exist_ok=True)
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    for target, r in result["targets"].items():
        print(
            f"{target:<9} dummy {r['dummy_test_macro_f1']:.4f}  best C {r['best_C']}  "
            f"cv {r['cv_macro_f1_mean']:.4f} +/- {r['cv_macro_f1_std']:.4f}  "
            f"test {r['test_macro_f1']:.4f}  acc {r['test_accuracy']:.4f}  "
            f"hard {r['hard_subset']['macro_f1']:.4f} (n={r['hard_subset']['n']})"
        )
        for style, s in r["style_macro_f1"].items():
            f1 = f"macro-F1 {s['macro_f1']:.4f}" if "macro_f1" in s else "macro-F1 not reported"
            print(f"  {style:<18} n={s['n']:<4} {f1}")
    print(f"wrote {OUT_JSON.relative_to(ROOT)}")


if __name__ == "__main__":
    # The Windows console defaults to cp1252, which cannot encode Arabic.
    sys.stdout.reconfigure(encoding="utf-8")
    main()

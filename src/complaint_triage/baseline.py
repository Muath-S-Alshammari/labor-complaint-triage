"""TF-IDF (char + word n-grams) and logistic regression baseline."""

import csv
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import FeatureUnion, Pipeline

from complaint_triage.build import verify_sha256
from complaint_triage.text import normalize_arabic

SEED = 42
MIN_GROUP_ROWS = 30


def read_verified_csv(csv_path: Path, sha_path: Path) -> tuple[list[dict[str, str]], str]:
    """Return (rows, sha256); raise ValueError before reading rows if the checksum differs."""
    digest = verify_sha256(csv_path, sha_path)
    with csv_path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f)), digest


def preprocess(text: str) -> str:
    # A custom preprocessor replaces TfidfVectorizer's own lowercasing, so Latin
    # words in code-mixed text are lowercased here instead.
    return normalize_arabic(text).lower()


def make_pipeline(C: float) -> Pipeline:
    features = FeatureUnion(
        [
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(2, 5),
                    min_df=2,
                    preprocessor=preprocess,
                    sublinear_tf=True,
                ),
            ),
            (
                "word",
                TfidfVectorizer(
                    analyzer="word",
                    ngram_range=(1, 2),
                    preprocessor=preprocess,
                    sublinear_tf=True,
                ),
            ),
        ]
    )
    clf = LogisticRegression(C=C, class_weight="balanced", max_iter=2000, random_state=SEED)
    return Pipeline([("features", features), ("clf", clf)])


def macro_f1_subset(
    y_true: list[str], y_pred: list[str], mask: list[bool]
) -> dict[str, float | int]:
    """n and macro-F1 over the rows where mask is True."""
    idx = [i for i, m in enumerate(mask) if m]
    f1 = f1_score(
        [y_true[i] for i in idx], [y_pred[i] for i in idx], average="macro", zero_division=0
    )
    return {"n": len(idx), "macro_f1": float(f1)}


def macro_f1_by_group(
    y_true: list[str], y_pred: list[str], groups: list[str]
) -> dict[str, dict[str, float | int]]:
    """n for every group; macro-F1 only for groups with at least MIN_GROUP_ROWS rows."""
    out: dict[str, dict[str, float | int]] = {}
    for group in sorted(set(groups)):
        mask = [g == group for g in groups]
        n = sum(mask)
        out[group] = macro_f1_subset(y_true, y_pred, mask) if n >= MIN_GROUP_ROWS else {"n": n}
    return out

"""Report train/test pairs whose char n-gram TF-IDF cosine similarity exceeds a threshold."""

import json
import sys
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from complaint_triage.split import dedup_split
from complaint_triage.v1_data import generate_v1_templates, load_handwritten, v1_split

ROOT = Path(__file__).resolve().parent.parent
HANDWRITTEN = ROOT / "data" / "raw" / "handwritten_v1.csv"
OUT = ROOT / "results" / "near_dup_check.json"
SEED = 42
THRESHOLD = 0.8
TOP_N = 10


def near_dup_report(train: list[tuple[str, str]], test: list[tuple[str, str]]) -> dict:
    train_texts = [t for t, _ in train]
    test_texts = [t for t, _ in test]
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
    vectorizer.fit(train_texts + test_texts)
    sim = cosine_similarity(vectorizer.transform(test_texts), vectorizer.transform(train_texts))

    hits = list(zip(*(sim > THRESHOLD).nonzero(), strict=True))
    test_rows_hit = len({i for i, _ in hits})
    # Exact copies are already counted by audit_v1.py; list distinct non-identical pairs.
    distinct = {
        (test_texts[i], train_texts[j]): float(sim[i, j])
        for i, j in hits
        if test_texts[i] != train_texts[j]
    }
    top = sorted(distinct.items(), key=lambda kv: kv[1], reverse=True)[:TOP_N]
    return {
        "train_rows": len(train),
        "test_rows": len(test),
        "pairs": len(hits),
        "test_rows_with_near_dup": test_rows_hit,
        "test_rows_with_near_dup_pct": round(100 * test_rows_hit / len(test), 2),
        "top_non_identical_pairs": [
            {"cosine": round(score, 4), "test": a, "train": b} for (a, b), score in top
        ],
    }


def main() -> None:
    rows = load_handwritten(HANDWRITTEN) + generate_v1_templates(SEED)
    result = {
        "seed": SEED,
        "threshold": THRESHOLD,
        "splits": {
            "v1": near_dup_report(*v1_split(rows)),
            "dedup": near_dup_report(*dedup_split(rows, seed=SEED)),
        },
    }

    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for name, report in result["splits"].items():
        print(f"== {name} split (cosine > {THRESHOLD}) ==")
        for key, value in report.items():
            if key != "top_non_identical_pairs":
                print(f"{key:<27}  {value}")
        print("top non-identical pairs:")
        for p in report["top_non_identical_pairs"]:
            print(f"  {p['cosine']:.4f}  test: {p['test']}  |  train: {p['train']}")
        print()
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    # The Windows console defaults to cp1252, which cannot encode Arabic.
    sys.stdout.reconfigure(encoding="utf-8")
    main()

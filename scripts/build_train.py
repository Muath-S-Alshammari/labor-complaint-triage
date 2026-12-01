"""Build data/processed/train.csv from labeled raw data, with no near copies of test rows."""

import csv
import json
import sys
from collections import Counter
from pathlib import Path

from complaint_triage.build import dedup, max_similarity_to_test, verify_sha256

ROOT = Path(__file__).resolve().parent.parent
TEST_CSV = ROOT / "data" / "test" / "test_v1.csv"
TEST_SHA = ROOT / "data" / "test" / "test_v1.sha256"
SOURCES = [
    ROOT / "data" / "raw" / "seed_v1_labeled.csv",
    ROOT / "data" / "raw" / "generated_v2.csv",
]
OUT_CSV = ROOT / "data" / "processed" / "train.csv"
OUT_JSON = ROOT / "results" / "train_build.json"
COLUMNS = ("text", "category", "urgency", "source")
THRESHOLD = 0.8


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main() -> None:
    try:
        test_sha = verify_sha256(TEST_CSV, TEST_SHA)
    except ValueError as e:
        raise SystemExit(str(e)) from None
    test = read_csv(TEST_CSV)

    rows = [{c: r[c] for c in COLUMNS} for path in SOURCES for r in read_csv(path)]
    unique, duplicates = dedup(rows)
    scores, nearest = max_similarity_to_test(
        [r["text"] for r in unique], [r["text"] for r in test]
    )

    train: list[dict[str, str]] = []
    kept_scores: list[float] = []
    near_test: list[dict] = []
    for row, score, j in zip(unique, scores, nearest, strict=True):
        if score > THRESHOLD:
            near_test.append({**row, "nearest_test_id": test[j]["id"], "cosine": round(score, 4)})
        else:
            train.append(row)
            kept_scores.append(score)

    max_cosine = max(kept_scores)
    if max_cosine >= THRESHOLD:
        raise SystemExit(f"max train-test cosine {max_cosine:.4f} is not below {THRESHOLD}")

    cat_urg: dict[str, dict[str, int]] = {}
    for r in train:
        cat_urg.setdefault(r["category"], Counter())[r["urgency"]] += 1
    result = {
        "test_sha256": test_sha,
        "threshold": THRESHOLD,
        "input_rows": dict(Counter(r["source"] for r in rows)),
        "exact_duplicates_removed": len(duplicates),
        "near_test_removed": len(near_test),
        "train_rows": len(train),
        "max_train_test_cosine": round(max_cosine, 4),
        "by_source": dict(Counter(r["source"] for r in train)),
        "by_category": dict(Counter(r["category"] for r in train)),
        "by_urgency": dict(Counter(r["urgency"] for r in train)),
        "by_category_urgency": {c: dict(u) for c, u in cat_urg.items()},
        "exact_duplicates": [{"text": r["text"], "source": r["source"]} for r in duplicates],
        "near_test_rows": sorted(near_test, key=lambda r: r["cosine"], reverse=True),
    }

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(train)
    OUT_JSON.parent.mkdir(exist_ok=True)
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    for key, value in result.items():
        if key not in ("exact_duplicates", "near_test_rows"):
            print(f"{key:<26}  {value}")
    print("near-test rows removed:")
    for r in result["near_test_rows"]:
        print(f"  {r['cosine']:.4f}  {r['nearest_test_id']}  {r['source']}  {r['text']}")
    print(f"wrote {OUT_CSV.relative_to(ROOT)} and {OUT_JSON.relative_to(ROOT)}")


if __name__ == "__main__":
    # The Windows console defaults to cp1252, which cannot encode Arabic.
    sys.stdout.reconfigure(encoding="utf-8")
    main()

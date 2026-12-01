"""Summarize the manual spot-check of training rows into results/train_spotcheck.json."""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPOTCHECK = ROOT / "data" / "review" / "train_spotcheck_v2.csv"
OUT = ROOT / "results" / "train_spotcheck.json"
# Seed used to draw the reviewed rows from data/processed/train.csv.
SAMPLE_SEED = 7


def main() -> None:
    with SPOTCHECK.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    bad = [line for line, r in enumerate(rows, start=2) if r["agree"] not in ("0", "1")]
    if bad:
        raise SystemExit(f"{SPOTCHECK.name}: agree must be 0 or 1 on lines {bad}")

    agreed = sum(r["agree"] == "1" for r in rows)
    result = {
        "sample_seed": SAMPLE_SEED,
        "rows": len(rows),
        "agreed": agreed,
        "disagreed": len(rows) - agreed,
        "agreement_rate_pct": round(100 * agreed / len(rows), 2),
    }

    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for key, value in result.items():
        print(f"{key:<18}  {value}")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

"""Freeze the reviewed test set into data/test/test_v1.csv with a SHA-256 checksum."""

import csv
import sys
from collections import Counter
from pathlib import Path

from complaint_triage.freeze import apply_review, write_frozen

ROOT = Path(__file__).resolve().parent.parent
REVIEWED = ROOT / "data" / "review" / "test_v1_reviewed.csv"
OUT_CSV = ROOT / "data" / "test" / "test_v1.csv"
OUT_SHA = ROOT / "data" / "test" / "test_v1.sha256"


def main() -> None:
    if OUT_CSV.exists():
        raise SystemExit(f"{OUT_CSV.relative_to(ROOT)} already exists; delete it by hand to refreeze")

    # utf-8-sig: the review file was saved with a BOM.
    with REVIEWED.open(encoding="utf-8-sig", newline="") as f:
        reviewed = list(csv.DictReader(f))
    try:
        rows = apply_review(reviewed)
    except ValueError as e:
        raise SystemExit(str(e)) from None

    kept_input = [r for r in reviewed if r["drop"].strip() != "1"]
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    digest = write_frozen(rows, OUT_CSV, OUT_SHA)

    print(f"input rows        {len(reviewed)}")
    print(f"dropped           {len(reviewed) - len(rows)}")
    print(f"kept              {len(rows)}")
    print(f"category fixes    {sum(bool(r['fix_category'].strip()) for r in kept_input)}")
    print(f"urgency fixes     {sum(bool(r['fix_urgency'].strip()) for r in kept_input)}")
    for column in ("category", "urgency", "style", "hard"):
        print(f"{column}: {dict(Counter(r[column] for r in rows))}")
    print(f"sha256            {digest}")
    print(f"wrote {OUT_CSV.relative_to(ROOT)} and {OUT_SHA.relative_to(ROOT)}")


if __name__ == "__main__":
    # The Windows console defaults to cp1252, which cannot encode Arabic.
    sys.stdout.reconfigure(encoding="utf-8")
    main()

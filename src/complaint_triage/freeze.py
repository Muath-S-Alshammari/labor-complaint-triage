"""Apply a manual review to the test set and write it with a SHA-256 checksum."""

import csv
import hashlib
from pathlib import Path

from complaint_triage.labels import CATEGORIES, STYLES, URGENCIES

OUTPUT_COLUMNS = ("id", "text", "category", "urgency", "style", "hard")


def apply_review(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    """Apply fix_category, fix_urgency and drop, then validate every kept row.

    Raises one ValueError listing all problems, so a review is fixed in one pass.
    """
    errors: list[str] = []
    kept: list[dict[str, str]] = []
    seen_ids: set[str] = set()
    seen_texts: set[str] = set()

    # Line numbers match the file: line 1 is the header.
    for line, row in enumerate(rows, start=2):
        rid = row["id"].strip()
        where = f"line {line} (id {rid!r})"
        if not rid:
            errors.append(f"{where}: empty id")
        elif rid in seen_ids:
            errors.append(f"{where}: duplicate id")
        seen_ids.add(rid)

        drop = row["drop"].strip()
        if drop not in ("", "1"):
            errors.append(f"{where}: drop must be empty or 1, got {drop!r}")
            continue
        if drop == "1":
            continue

        out = {
            "id": rid,
            "text": row["text"],
            "category": row["fix_category"].strip() or row["category"].strip(),
            "urgency": row["fix_urgency"].strip() or row["urgency"].strip(),
            "style": row["style"].strip(),
            "hard": row["hard"].strip(),
        }
        for column, allowed in (
            ("category", CATEGORIES),
            ("urgency", URGENCIES),
            ("style", STYLES),
            ("hard", ("0", "1")),
        ):
            if out[column] not in allowed:
                errors.append(f"{where}: invalid {column} {out[column]!r}")

        text = out["text"].strip()
        if not text:
            errors.append(f"{where}: empty text")
        elif text in seen_texts:
            errors.append(f"{where}: duplicate text")
        seen_texts.add(text)

        kept.append(out)

    if errors:
        raise ValueError(f"{len(errors)} problem(s) in review:\n" + "\n".join(errors))
    return kept


def write_frozen(rows: list[dict[str, str]], csv_path: Path, sha_path: Path) -> str:
    """Write rows as UTF-8 (no BOM, LF endings) and a sha256sum-format checksum file."""
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    digest = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    sha_path.write_text(f"{digest}  {csv_path.name}\n", encoding="utf-8", newline="\n")
    return digest

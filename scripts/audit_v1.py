"""Reproduce the v1 data and split with a fixed seed and count test rows leaked from train."""

import json
import sys
from pathlib import Path

from complaint_triage.v1_data import generate_v1_templates, load_seed_v1, v1_split

ROOT = Path(__file__).resolve().parent.parent
SEED_V1_CSV = ROOT / "data" / "raw" / "seed_v1.csv"
OUT = ROOT / "results" / "audit_v1.json"
SEED = 42


def main() -> None:
    seed_v1 = load_seed_v1(SEED_V1_CSV)
    templates = generate_v1_templates(SEED)
    rows = seed_v1 + templates
    train, test = v1_split(rows)

    train_texts = {text for text, _ in train}
    seed_v1_texts = {text for text, _ in seed_v1}
    leaked = [text for text, _ in test if text in train_texts]
    leaked_seed_v1 = sum(text in seed_v1_texts for text in leaked)
    test_seed_v1 = sum(text in seed_v1_texts for text, _ in test)

    result = {
        "seed": SEED,
        "rows_total": len(rows),
        "rows_seed_v1": len(seed_v1),
        "rows_template": len(templates),
        "unique_texts": len({text for text, _ in rows}),
        "unique_template_texts": len({text for text, _ in templates}),
        "train_rows": len(train),
        "test_rows": len(test),
        "test_rows_in_train": len(leaked),
        "test_rows_in_train_pct": round(100 * len(leaked) / len(test), 2),
        "test_seed_v1_rows": test_seed_v1,
        "test_seed_v1_rows_in_train": leaked_seed_v1,
        "test_template_rows": len(test) - test_seed_v1,
        "test_template_rows_in_train": len(leaked) - leaked_seed_v1,
    }

    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    width = max(len(k) for k in result)
    for key, value in result.items():
        print(f"{key:<{width}}  {value}")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    # The Windows console defaults to cp1252, which cannot encode Arabic.
    sys.stdout.reconfigure(encoding="utf-8")
    main()

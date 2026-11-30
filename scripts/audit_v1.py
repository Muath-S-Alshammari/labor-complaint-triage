"""Reproduce the v1 data and split with a fixed seed and count test rows leaked from train."""

import json
import sys
from pathlib import Path

from complaint_triage.v1_data import generate_v1_templates, load_handwritten, v1_split

ROOT = Path(__file__).resolve().parent.parent
HANDWRITTEN = ROOT / "data" / "raw" / "handwritten_v1.csv"
OUT = ROOT / "results" / "audit_v1.json"
SEED = 42


def main() -> None:
    handwritten = load_handwritten(HANDWRITTEN)
    templates = generate_v1_templates(SEED)
    rows = handwritten + templates
    train, test = v1_split(rows)

    train_texts = {text for text, _ in train}
    handwritten_texts = {text for text, _ in handwritten}
    leaked = [text for text, _ in test if text in train_texts]
    leaked_handwritten = sum(text in handwritten_texts for text in leaked)
    test_handwritten = sum(text in handwritten_texts for text, _ in test)

    result = {
        "seed": SEED,
        "rows_total": len(rows),
        "rows_handwritten": len(handwritten),
        "rows_template": len(templates),
        "unique_texts": len({text for text, _ in rows}),
        "unique_template_texts": len({text for text, _ in templates}),
        "train_rows": len(train),
        "test_rows": len(test),
        "test_rows_in_train": len(leaked),
        "test_rows_in_train_pct": round(100 * len(leaked) / len(test), 2),
        "test_handwritten_rows": test_handwritten,
        "test_handwritten_rows_in_train": leaked_handwritten,
        "test_template_rows": len(test) - test_handwritten,
        "test_template_rows_in_train": len(leaked) - leaked_handwritten,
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

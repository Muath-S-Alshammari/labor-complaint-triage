"""Extract the hand-written v1 examples from the prototype notebook into a CSV."""

import ast
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK = ROOT / "notebooks" / "v1_prototype.ipynb"
OUT = ROOT / "data" / "raw" / "handwritten_v1.csv"
EXPECTED_ROWS = 382


def extract(notebook: Path) -> list[tuple[str, str]]:
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    source = next(
        "".join(c["source"]) for c in cells if "".join(c["source"]).startswith("data = [")
    )
    # Parse the cell instead of executing it: only the `data` literal is needed.
    assign = ast.parse(source).body[0]
    return ast.literal_eval(assign.value)


def main() -> None:
    rows = extract(NOTEBOOK)
    if len(rows) != EXPECTED_ROWS:
        raise SystemExit(f"expected {EXPECTED_ROWS} rows, got {len(rows)}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["text", "label"])
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

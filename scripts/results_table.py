"""Rewrite the README Results block from results/baseline_tfidf_lr.json, arabert.json and selective.json."""

from pathlib import Path

from complaint_triage.results_table import build_readme

ROOT = Path(__file__).resolve().parent.parent
README = ROOT / "README.md"


def main() -> None:
    README.write_text(build_readme(ROOT), encoding="utf-8", newline="\n")
    print(f"wrote {README.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

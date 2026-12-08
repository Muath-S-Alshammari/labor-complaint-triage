from pathlib import Path

from complaint_triage.results_table import END, START, build_readme, update_readme

ROOT = Path(__file__).resolve().parent.parent


def test_readme_results_block_matches_results_json():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert build_readme(ROOT) == readme, "run: uv run python scripts/results_table.py"


def test_update_readme_adds_section_when_markers_missing():
    assert update_readme("# Title\n", "table") == f"# Title\n\n## Results\n\n{START}\ntable\n{END}\n"


def test_update_readme_replaces_only_the_block():
    readme = f"# Title\n\n{START}\nold\n{END}\n\n## Next\n"
    assert update_readme(readme, "new") == f"# Title\n\n{START}\nnew\n{END}\n\n## Next\n"

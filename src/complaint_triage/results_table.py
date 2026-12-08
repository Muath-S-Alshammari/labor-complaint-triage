import json
from pathlib import Path

START = "<!-- results:start -->"
END = "<!-- results:end -->"
MIN_GROUP_N = 30
TARGETS = ("category", "urgency")
# Only the final 10-epoch AraBERT run is stored; the earlier value lives in max_epochs_note.
PREVIOUS_MAX_EPOCHS = 6


def _f(x: float) -> str:
    return f"{x:.3f}"


def render_block(baseline: dict, arabert: dict) -> str:
    if baseline["test_sha256"] != arabert["test_sha256"]:
        raise ValueError("baseline and AraBERT results were scored on different test sets")
    b = baseline["targets"]
    a = arabert["targets"]
    n_seeds = len(arabert["hyperparameters"]["seeds"])
    styles = b["category"]["style_macro_f1"]
    big = [s for s in styles if styles[s]["n"] >= MIN_GROUP_N]
    small = sorted((s for s in styles if s not in big), key=lambda s: -styles[s]["n"])

    lines = [
        "Test macro-F1.",
        "",
        "| Model | Category | Urgency |",
        "|---|---|---|",
        "| Majority-class dummy | "
        + " | ".join(_f(b[t]["dummy_test_macro_f1"]) for t in TARGETS)
        + " |",
        "| TF-IDF + LR | " + " | ".join(_f(b[t]["test_macro_f1"]) for t in TARGETS) + " |",
        f"| AraBERT (mean ± std over {n_seeds} seeds) | "
        + " | ".join(
            f"{_f(a[t]['test_macro_f1_mean'])} ± {_f(a[t]['test_macro_f1_std'])}" for t in TARGETS
        )
        + " |",
        "",
        "Test macro-F1 by subset. The AraBERT columns are one model per target, the seed with the"
        f" best validation macro-F1 (category: seed {a['category']['selected_seed']},"
        f" urgency: seed {a['urgency']['selected_seed']}), not the {n_seeds}-seed mean.",
        "",
        "| Subset | n | Category TF-IDF + LR | Category AraBERT (selected) "
        "| Urgency TF-IDF + LR | Urgency AraBERT (selected) |",
        "|---|---|---|---|---|---|",
    ]

    def row(name: str, n: int, get) -> str:
        cells = []
        for t in TARGETS:
            cells += [_f(get(b[t])["macro_f1"]), _f(get(a[t]["selected"])["macro_f1"])]
        return f"| {name} | {n} | " + " | ".join(cells) + " |"

    for s in big:
        lines.append(row(f"style: {s}", styles[s]["n"], lambda r, s=s: r["style_macro_f1"][s]))
    hard = b["category"]["hard_subset"]
    lines.append(row("hard (hard = 1)", hard["n"], lambda r: r["hard_subset"]))

    split = a["category"]
    lines += [
        "",
        "How to read these numbers:",
        "",
        "- All data, train and test, is synthetic (LLM-generated).",
        f"- The test set has {baseline['test_rows']} rows drafted with an LLM. Every label was"
        " reviewed by a human, the file is frozen with a SHA-256 hash, and it was checked for"
        " near duplicates against train.",
        f"- AraBERT trains on {split['train_rows']} rows and holds out {split['val_rows']} for"
        f" validation (early stopping and seed selection). TF-IDF + LR trains on all"
        f" {baseline['train_rows']} rows (C chosen by cross-validation).",
        "- The test set was scored more than once during development. Baseline: the C grid was"
        " widened and lowercasing was added. AraBERT: max_epochs was raised from"
        f" {PREVIOUS_MAX_EPOCHS} to {arabert['hyperparameters']['max_epochs']}. Both changes came"
        " from cross-validation or validation scores, not test scores. Only the final runs are"
        " stored.",
    ]
    if small:
        parts = [f"{s} (n {styles[s]['n']})" for s in small]
        listed = parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]
        verb = "is" if len(parts) == 1 else "are"
        lines.append(
            f"- Style {listed} {verb} too small to score (groups under {MIN_GROUP_N} rows get no"
            " macro-F1)."
        )

    lines += [
        "",
        "Reproduce:",
        "",
        "```",
        "uv run python scripts/run_baseline.py                  # -> results/baseline_tfidf_lr.json",
        "uv run --group train python scripts/train_arabert.py   # -> results/arabert.json",
        "uv run python scripts/results_table.py                 # -> this section of README.md",
        "```",
    ]
    return "\n".join(lines)


def update_readme(readme: str, block: str) -> str:
    if START not in readme or END not in readme:
        return readme.rstrip("\n") + f"\n\n## Results\n\n{START}\n{block}\n{END}\n"
    head, rest = readme.split(START, 1)
    _, tail = rest.split(END, 1)
    return f"{head}{START}\n{block}\n{END}{tail}"


def build_readme(root: Path) -> str:
    results = root / "results"
    baseline = json.loads((results / "baseline_tfidf_lr.json").read_text(encoding="utf-8"))
    arabert = json.loads((results / "arabert.json").read_text(encoding="utf-8"))
    readme = (root / "README.md").read_text(encoding="utf-8")
    return update_readme(readme, render_block(baseline, arabert))

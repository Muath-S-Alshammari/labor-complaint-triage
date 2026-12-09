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


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def render_selective(selective: dict) -> list[str]:
    s = selective["targets"]
    lines = [
        "Selective prediction with the selected AraBERT models. A complaint goes to human review"
        " when its max softmax probability is below the threshold. The threshold was set on"
        f" validation at {selective['target_accuracy']:.0%} target accuracy, then applied once to"
        " the test set. Validation also chose the saved seed, so the threshold may be slightly"
        " optimistic.",
        "",
        "| Target | Threshold | Test coverage | Accepted accuracy | Accepted macro-F1 "
        f"| Sent to review | AURC | ECE ({selective['ece_bins']} bins) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for t in TARGETS:
        r = s[t]["test"]
        lines.append(
            f"| {t} | {s[t]['threshold']:.4f} | {_pct(r['coverage'])} | {_f(r['accepted_accuracy'])}"
            f" | {_f(r['accepted_macro_f1'])} | {r['review_rows']} | {_f(r['aurc'])}"
            f" | {_f(r['ece'])} |"
        )
    urgency = s["urgency"]["test"]
    lines += [
        "",
        "Test accuracy on the most confident rows at fixed coverage.",
        "",
        "| Coverage | Category | Urgency |",
        "|---|---|---|",
    ]
    by_target = [s[t]["test"]["accuracy_at_coverage"] for t in TARGETS]
    for points in zip(*by_target, strict=True):
        lines.append(
            f"| {points[0]['coverage']:.0%} | " + " | ".join(_f(p["accuracy"]) for p in points) + " |"
        )
    lines += [
        "",
        f"Urgency: {urgency['urgent_accepted_wrong']} of {urgency['urgent_rows']} true عاجل test"
        " rows were auto-accepted with a wrong label.",
    ]
    return lines


def render_safety(safety: dict) -> list[str]:
    t = safety["test"]
    tr = safety["train"]
    terms = safety["term_list"]

    def by_urgency(r: dict) -> str:
        return ", ".join(
            f"{u} {r['flagged_by_true_urgency'][u]} of {r['rows_by_true_urgency'][u]}"
            for u in r["rows_by_true_urgency"]
        )

    lines = [
        f"Safety escalation. A frozen term list (version {terms['version']}, sha256"
        f" {terms['sha256'][:12]}) sends a complaint to human review when it matches. It never"
        " changes a model label. Before = thresholds only; after = thresholds or a safety term.",
        "",
        "| Test | Before | After |",
        "|---|---|---|",
    ]
    rows = [
        ("Urgency coverage", "urgency", "coverage", _pct),
        ("Urgency accepted accuracy", "urgency", "accepted_accuracy", _f),
        ("True عاجل auto-accepted with wrong urgency", "urgency", "urgent_auto_wrong", str),
        ("Auto-routed (both targets)", "overall", "coverage", _pct),
        ("Auto-routed accuracy (both labels right)", "overall", "accepted_accuracy", _f),
        ("True عاجل auto-routed with a wrong label", "overall", "urgent_auto_wrong", str),
    ]
    for name, part, key, fmt in rows:
        lines.append(f"| {name} | {fmt(t[part]['before'][key])} | {fmt(t[part]['after'][key])} |")
    lines += [
        "",
        f"Flagged: {t['flagged_rows']} of {t['rows']} test rows ({_pct(t['flagged_rate'])}; by"
        f" true urgency {by_urgency(t)}) and {tr['flagged_rows']} of {tr['rows']} training rows"
        f" ({_pct(tr['flagged_rate'])}; {by_urgency(tr)}).",
    ]
    return lines


def render_block(baseline: dict, arabert: dict, selective: dict, safety: dict) -> str:
    shas = {r["test_sha256"] for r in (baseline, arabert, selective, safety)}
    if len(shas) != 1:
        raise ValueError(
            "baseline, AraBERT, selective and safety results were scored on different test sets"
        )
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
    lines += [""] + render_selective(selective)
    lines += [""] + render_safety(safety)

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
        "uv run python scripts/run_baseline.py                         # -> results/baseline_tfidf_lr.json",
        "uv run --group train python scripts/train_arabert.py          # -> results/arabert.json",
        "uv run --group train python scripts/selective_prediction.py   # -> results/selective.json",
        "uv run --group train python scripts/safety_eval.py            # -> results/safety.json",
        "uv run python scripts/results_table.py                        # -> this section of README.md",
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
    selective = json.loads((results / "selective.json").read_text(encoding="utf-8"))
    safety = json.loads((results / "safety.json").read_text(encoding="utf-8"))
    readme = (root / "README.md").read_text(encoding="utf-8")
    return update_readme(readme, render_block(baseline, arabert, selective, safety))

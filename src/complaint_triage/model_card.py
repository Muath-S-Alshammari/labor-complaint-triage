"""Torch-free Hugging Face model cards built from results/arabert.json and results/selective.json."""

import json
from pathlib import Path

from complaint_triage.results_table import MIN_GROUP_N, PREVIOUS_MAX_EPOCHS

GITHUB_URL = "https://github.com/Muath-S-Alshammari/labor-complaint-triage"
HUB_NAMESPACE = "Muath-S-Alshammari"
TARGETS = ("category", "urgency")
DISCLAIMER = "Not an official HRSD system. Trained and evaluated on synthetic data only."
EXAMPLE_TEXT = "لم يصرف لي راتب الشهرين الماضيين ولا أحد يرد علي"

TASKS = {
    "category": "the category of an Arabic labor complaint",
    "urgency": "the urgency of an Arabic labor complaint",
}
GLOSSES = {
    "الأجور": "wages: salary delay or stop, deductions, overtime, allowances, end-of-service pay",
    "بيئة العمل": "work environment: harassment, assault, injury, unsafe site, housing",
    "العقود": "contracts: contract terms, renewal, dismissal, withheld documents, iqama, travel bans",
    "التوظيف": "hiring: job ads, interviews, hiring discrimination, recruitment offices, visa fraud",
    "الإجازات": "leave: annual, sick and holiday leave, leave balance, exit/re-entry for leave",
    "عاجل": "urgent: risk to safety or dignity, or total deprivation",
    "متوسط": "medium: ongoing financial or contractual harm without direct danger",
    "عادي": "normal: inquiries, minor or administrative issues",
}


def repo_id(target: str) -> str:
    return f"{HUB_NAMESPACE}/labor-complaint-triage-arabert-{target}"


def _f(x: float) -> str:
    return f"{x:.3f}"


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def card_labels(arabert: dict, target: str) -> list[str]:
    """Labels in model id order (the training script assigns ids in this order)."""
    return arabert["targets"][target]["selected"]["confusion_matrix"]["labels"]


def render_model_card(target: str, arabert: dict, selective: dict) -> str:
    if arabert["test_sha256"] != selective["test_sha256"]:
        raise ValueError("AraBERT and selective results were scored on different test sets")
    a = arabert["targets"][target]
    s = selective["targets"][target]
    hp = arabert["hyperparameters"]
    sel = a["selected"]
    report = sel["classification_report"]
    run = next(r for r in a["runs"] if r["seed"] == a["selected_seed"])
    labels = card_labels(arabert, target)
    n_seeds = len(hp["seeds"])
    repo = repo_id(target)
    test = s["test"]
    small = [(k, v["n"]) for k, v in sel["style_macro_f1"].items() if "macro_f1" not in v]
    scored = [(k, v) for k, v in sel["style_macro_f1"].items() if "macro_f1" in v]

    lines = [
        "---",
        "language: ar",
        "license: mit",
        "library_name: transformers",
        "pipeline_tag: text-classification",
        f"base_model: {arabert['model']}",
        "---",
        "",
        f"# {repo.split('/')[1]}",
        "",
        f"Predicts {TASKS[target]}. Fine-tuned from {arabert['model']}. Part of {GITHUB_URL}.",
        "",
        DISCLAIMER,
        "",
        "## Labels",
        "",
        "| id | Label | Meaning |",
        "|---|---|---|",
    ]
    lines += [f"| {i} | {label} | {GLOSSES[label]} |" for i, label in enumerate(labels)]
    lines += [
        "",
        "## Intended use",
        "",
        "A research prototype and demo of Arabic complaint triage with human review of"
        " low-confidence predictions. Not for decisions about real complaints or real people.",
        "",
        "## Training",
        "",
        f"- Base model: {arabert['model']} (revision {arabert['model_revision']}).",
        f"- Data: {arabert['train_rows']} synthetic (LLM-generated) complaints, split stratified on"
        f" {target} into {a['train_rows']} train and {a['val_rows']} validation rows"
        f" (val_size {hp['val_size']}, split seed {hp['split_seed']}).",
        f"- Seeds {', '.join(map(str, hp['seeds']))} were trained. This model is seed"
        f" {a['selected_seed']}, chosen by validation macro-F1 ({_f(run['val_macro_f1'])}).",
        f"- Epochs: at most {hp['max_epochs']} with early stopping (patience"
        f" {hp['early_stopping_patience']}). This run stopped after {run['epochs_run']} epochs; the"
        f" weights are from epoch {run['best_epoch']}.",
        f"- Learning rate {hp['learning_rate']}, batch size {hp['batch_size']}, max length"
        f" {hp['max_length']} tokens, {hp['loss']}, {hp['input']}.",
        "",
        "## Test results",
        "",
        f"The test set has {arabert['test_rows']} synthetic rows drafted with an LLM. Every label was"
        " reviewed by a human, the file is frozen with a SHA-256 hash"
        f" ({arabert['test_sha256']}), and it was checked for near duplicates against train. The"
        " test set was scored more than once during development: max_epochs was raised from"
        f" {PREVIOUS_MAX_EPOCHS} to {hp['max_epochs']} based on validation scores.",
        "",
        f"- This model (seed {a['selected_seed']}): macro-F1 {_f(run['test_macro_f1'])},"
        f" accuracy {_f(run['test_accuracy'])}.",
        f"- Mean ± std over {n_seeds} seeds: macro-F1 {_f(a['test_macro_f1_mean'])} ±"
        f" {_f(a['test_macro_f1_std'])} ({arabert['std']}).",
        "",
        "| Label | Precision | Recall | F1 | Test rows |",
        "|---|---|---|---|---|",
    ]
    for label in labels:
        r = report[label]
        lines.append(
            f"| {label} | {_f(r['precision'])} | {_f(r['recall'])} | {_f(r['f1-score'])}"
            f" | {int(r['support'])} |"
        )
    lines += [""]
    lines += [f"- Style {k} (n {v['n']}): macro-F1 {_f(v['macro_f1'])}." for k, v in scored]
    lines += [
        f"- Hard subset (n {sel['hard_subset']['n']}): macro-F1"
        f" {_f(sel['hard_subset']['macro_f1'])}.",
        "",
        "## Selective prediction",
        "",
        "A prediction goes to human review when its max softmax probability is below"
        f" {s['threshold']:.4f}. The threshold is the lowest validation confidence at which accepted"
        f" validation rows reach {selective['target_accuracy']:.0%} accuracy; it was then applied"
        " once to the test set. Validation also chose the seed, so the threshold may be slightly"
        " optimistic.",
        "",
        f"- Test coverage: {_pct(test['coverage'])} ({test['accepted_rows']} of"
        f" {selective['test_rows']} rows accepted, {test['review_rows']} sent to review).",
        f"- Accepted accuracy: {_f(test['accepted_accuracy'])}.",
    ]
    if "urgent_rows" in test:
        lines.append(
            f"- {test['urgent_accepted_wrong']} of {test['urgent_rows']} true عاجل test rows were"
            " auto-accepted with a wrong label."
        )
    lines += [
        "- These numbers were measured in float32. The test results above came from bf16"
        " autocast, so a few borderline predictions differ.",
        "",
        "## Limitations",
        "",
        "- Synthetic data only. Real complaints differ in vocabulary, length, spelling and noise;"
        " expect lower scores on them.",
        f"- Small test set ({arabert['test_rows']} rows). Across {n_seeds} seeds the test macro-F1"
        f" std is {_f(a['test_macro_f1_std'])}, so smaller differences are not meaningful.",
    ]
    if small:
        parts = ", ".join(f"{k} (n {n})" for k, n in small)
        lines.append(
            f"- Small style groups are not scored (under {MIN_GROUP_N} test rows): {parts}."
        )
    lines += [
        f"- The longest training text has {arabert['truncation']['max_train_tokens']} tokens."
        " Longer complaints are out of distribution.",
        "- The threshold is valid only for these exact weights.",
        "",
        "## Usage",
        "",
        "```python",
        "import torch",
        "from transformers import AutoModelForSequenceClassification, AutoTokenizer",
        "",
        f'repo = "{repo}"',
        "tokenizer = AutoTokenizer.from_pretrained(repo)",
        "model = AutoModelForSequenceClassification.from_pretrained(repo).eval()",
        "",
        f'text = "{EXAMPLE_TEXT}"',
        f'enc = tokenizer(text, truncation=True, max_length={selective["max_length"]},'
        ' return_tensors="pt")',
        "with torch.inference_mode():",
        "    probs = model(**enc).logits.softmax(dim=-1)[0]",
        "confidence, idx = probs.max(dim=-1)",
        "label = model.config.id2label[idx.item()]",
        f"needs_review = confidence.item() < {s['threshold']!r}",
        "```",
        "",
    ]
    return "\n".join(lines)


def build_model_card(root: Path, target: str) -> str:
    results = root / "results"
    arabert = json.loads((results / "arabert.json").read_text(encoding="utf-8"))
    selective = json.loads((results / "selective.json").read_text(encoding="utf-8"))
    return render_model_card(target, arabert, selective)

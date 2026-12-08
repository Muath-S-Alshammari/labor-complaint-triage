import json
from pathlib import Path

import pytest

from complaint_triage.labels import CATEGORIES, URGENCIES
from complaint_triage.model_card import (
    DISCLAIMER,
    GITHUB_URL,
    TARGETS,
    build_model_card,
    card_labels,
    render_model_card,
    repo_id,
)

ROOT = Path(__file__).resolve().parent.parent
ARABERT = json.loads((ROOT / "results" / "arabert.json").read_text(encoding="utf-8"))
SELECTIVE = json.loads((ROOT / "results" / "selective.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("target", TARGETS)
def test_card_has_metadata_disclaimer_and_link(target):
    card = build_model_card(ROOT, target)
    front = card.split("---\n")[1]
    assert front.splitlines() == [
        "language: ar",
        "license: mit",
        "library_name: transformers",
        "pipeline_tag: text-classification",
        "base_model: aubmindlab/bert-base-arabertv02",
    ]
    assert DISCLAIMER in card
    assert GITHUB_URL in card
    assert f'repo = "{repo_id(target)}"' in card


@pytest.mark.parametrize("target", TARGETS)
def test_card_numbers_match_results_json(target):
    card = build_model_card(ROOT, target)
    a = ARABERT["targets"][target]
    s = SELECTIVE["targets"][target]
    run = next(r for r in a["runs"] if r["seed"] == a["selected_seed"])
    expected = [
        f"seed {a['selected_seed']}): macro-F1 {run['test_macro_f1']:.3f}",
        f"macro-F1 {a['test_macro_f1_mean']:.3f} ± {a['test_macro_f1_std']:.3f}",
        f"below {s['threshold']:.4f}",
        f"Test coverage: {100 * s['test']['coverage']:.1f}%",
        f"Accepted accuracy: {s['test']['accepted_accuracy']:.3f}",
        f"< {s['threshold']!r}",
        f"stopped after {run['epochs_run']} epochs; the weights are from epoch {run['best_epoch']}",
        f"{a['train_rows']} train and {a['val_rows']} validation rows",
        f"The test set has {ARABERT['test_rows']} synthetic rows",
    ]
    for text in expected:
        assert text in card, text


def test_card_labels_follow_model_id_order():
    assert card_labels(ARABERT, "category") == list(CATEGORIES)
    assert card_labels(ARABERT, "urgency") == list(URGENCIES)


@pytest.mark.parametrize("target", TARGETS)
def test_unscored_style_groups_are_listed(target):
    card = build_model_card(ROOT, target)
    styles = ARABERT["targets"][target]["selected"]["style_macro_f1"]
    unscored = [f"{k} (n {v['n']})" for k, v in styles.items() if "macro_f1" not in v]
    assert unscored
    for text in unscored:
        assert text in card


def test_card_rejects_mismatched_test_sets():
    selective = {**SELECTIVE, "test_sha256": "0" * 64}
    with pytest.raises(ValueError, match="different test sets"):
        render_model_card("category", ARABERT, selective)

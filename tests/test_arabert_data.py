from collections import Counter

import pytest

from complaint_triage.arabert_data import (
    balanced_class_weights,
    label_maps,
    stratified_split,
)

ROWS = [{"text": f"t{i}", "y": "a" if i < 60 else "b"} for i in range(100)]


def test_label_maps_follow_tuple_order_and_invert():
    label2id, id2label = label_maps(("x", "y", "z"))
    assert label2id == {"x": 0, "y": 1, "z": 2}
    assert id2label == {0: "x", 1: "y", 2: "z"}


def test_stratified_split_sizes_and_proportions():
    train, val = stratified_split(ROWS, "y", val_size=0.15, seed=42)
    assert len(train) == 85
    assert len(val) == 15
    assert Counter(r["y"] for r in val) == {"a": 9, "b": 6}


def test_stratified_split_is_disjoint_and_complete():
    train, val = stratified_split(ROWS, "y", val_size=0.15, seed=42)
    train_texts = {r["text"] for r in train}
    val_texts = {r["text"] for r in val}
    assert not train_texts & val_texts
    assert train_texts | val_texts == {r["text"] for r in ROWS}


def test_stratified_split_is_deterministic():
    assert stratified_split(ROWS, "y", 0.15, 42) == stratified_split(ROWS, "y", 0.15, 42)


def test_balanced_class_weights_formula_and_order():
    # 4 rows, 2 classes: a -> 4 / (2 * 3), b -> 4 / (2 * 1).
    assert balanced_class_weights(["a", "a", "a", "b"], ("b", "a")) == pytest.approx([2.0, 2 / 3])


def test_balanced_class_weights_missing_label_raises():
    with pytest.raises(ValueError):
        balanced_class_weights(["a", "a"], ("a", "b"))

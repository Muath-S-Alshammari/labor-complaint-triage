from pathlib import Path

import pytest

from complaint_triage.split import dedup_split
from complaint_triage.v1_data import load_handwritten

HANDWRITTEN = Path(__file__).resolve().parent.parent / "data" / "raw" / "handwritten_v1.csv"

LABELS = ["a", "b", "c"]
# 20 distinct texts per label, each repeated 3 times: 180 rows, 60 unique.
ROWS = [(f"{label}-{i}", label) for label in LABELS for i in range(20)] * 3


def test_no_text_in_both_splits():
    train, test = dedup_split(ROWS)
    assert not {t for t, _ in train} & {t for t, _ in test}


def test_no_duplicates_within_splits():
    train, test = dedup_split(ROWS)
    for split in (train, test):
        texts = [t for t, _ in split]
        assert len(texts) == len(set(texts))


def test_all_unique_texts_kept():
    train, test = dedup_split(ROWS)
    assert {t for t, _ in train + test} == {t for t, _ in ROWS}


def test_test_size_is_fraction_of_unique_rows():
    _, test = dedup_split(ROWS, test_size=0.25)
    assert len(test) == 15


def test_every_label_in_test():
    _, test = dedup_split(ROWS)
    assert {label for _, label in test} == set(LABELS)


def test_same_seed_same_split():
    assert dedup_split(ROWS, seed=7) == dedup_split(ROWS, seed=7)


def test_different_seed_different_split():
    assert dedup_split(ROWS, seed=1) != dedup_split(ROWS, seed=2)


def test_surrounding_whitespace_counts_as_duplicate():
    rows = ROWS + [(f" {text} ", label) for text, label in ROWS]
    train, test = dedup_split(rows)
    assert len(train) + len(test) == 60


def test_conflicting_labels_raise():
    rows = ROWS + [("a-0 ", "b")]
    with pytest.raises(ValueError, match="Conflicting labels"):
        dedup_split(rows)


def test_handwritten_csv_shape():
    rows = load_handwritten(HANDWRITTEN)
    assert len(rows) == 382
    assert len({label for _, label in rows}) == 5

import csv
from collections import Counter
from pathlib import Path

from complaint_triage.labels import CATEGORIES, STYLES, URGENCIES

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"


def read(name: str) -> list[dict[str, str]]:
    with (RAW / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_seed_v1_labeled_matches_source():
    source, labeled = read("seed_v1.csv"), read("seed_v1_labeled.csv")
    assert len(labeled) == 382
    assert [r["text"] for r in labeled] == [r["text"] for r in source]
    for r in labeled:
        assert r["category"] in CATEGORIES
        assert r["urgency"] in URGENCIES
        assert r["source"] == "seed_v1"


def test_relabel_log_explains_every_category_change():
    source, labeled = read("seed_v1.csv"), read("seed_v1_labeled.csv")
    log = {int(r["line"]): r for r in read("relabel_log_v1.csv")}
    # Line numbers match seed_v1.csv: line 1 is the header.
    for line, (src, lab) in enumerate(zip(source, labeled, strict=True), start=2):
        if line in log:
            entry = log[line]
            assert entry["text"] == src["text"] and entry["old"] == src["label"]
            assert lab["category"] == entry["new"] != entry["old"]
            assert entry["rule"]
        else:
            assert lab["category"] == src["label"]
    assert all(2 <= line <= len(source) + 1 for line in log)


def test_generated_v2_counts():
    rows = read("generated_v2.csv")
    assert len(rows) == 500
    assert len({r["text"].strip() for r in rows}) == 500

    # Counts as generated, before relabel_log_v2.csv was applied.
    expected_category = Counter(dict.fromkeys(CATEGORIES, 100))
    expected_urgency = {c: Counter({"عاجل": 30, "متوسط": 40, "عادي": 30}) for c in CATEGORIES}
    by_text = {r["text"]: r for r in rows}
    for entry in read("relabel_log_v2.csv"):
        row = by_text[entry["text"]]
        assert row["category"] == entry["new"] != entry["old"]
        assert entry["rule"]
        level = row["urgency"]
        expected_category[entry["old"]] -= 1
        expected_category[entry["new"]] += 1
        expected_urgency[entry["old"]][level] -= 1
        expected_urgency[entry["new"]][level] += 1

    assert Counter(r["category"] for r in rows) == expected_category
    for category in CATEGORIES:
        urgency = Counter(r["urgency"] for r in rows if r["category"] == category)
        assert urgency == expected_urgency[category]
    assert {r["style"] for r in rows} <= set(STYLES)
    assert {r["source"] for r in rows} == {"generated_v2"}

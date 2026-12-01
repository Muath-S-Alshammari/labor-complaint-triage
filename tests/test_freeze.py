import csv
import hashlib

import pytest

from complaint_triage.freeze import OUTPUT_COLUMNS, apply_review, write_frozen


def row(**overrides: str) -> dict[str, str]:
    base = {
        "id": "t001",
        "text": "الراتب متأخر شهر",
        "category": "الأجور",
        "urgency": "متوسط",
        "style": "saudi_colloquial",
        "hard": "0",
        "fix_category": "",
        "fix_urgency": "",
        "drop": "",
    }
    return base | overrides


def test_unchanged_row_keeps_only_output_columns():
    [out] = apply_review([row()])
    assert tuple(out) == OUTPUT_COLUMNS
    assert out == {k: row()[k] for k in OUTPUT_COLUMNS}


def test_fix_category_overrides():
    [out] = apply_review([row(fix_category="العقود")])
    assert out["category"] == "العقود"


def test_fix_urgency_overrides():
    [out] = apply_review([row(fix_urgency="عاجل")])
    assert out["urgency"] == "عاجل"


def test_blank_fix_keeps_original():
    [out] = apply_review([row(fix_category="  ", fix_urgency=" ")])
    assert (out["category"], out["urgency"]) == ("الأجور", "متوسط")


def test_drop_removes_row():
    rows = [row(), row(id="t002", text="نص آخر", drop="1")]
    assert [r["id"] for r in apply_review(rows)] == ["t001"]


@pytest.mark.parametrize("value", ["yes", "0", "x"])
def test_drop_other_value_raises(value):
    with pytest.raises(ValueError, match="drop must be empty or 1"):
        apply_review([row(drop=value)])


@pytest.mark.parametrize(
    "overrides, column",
    [
        ({"category": "رواتب"}, "category"),
        ({"urgency": "مهم"}, "urgency"),
        ({"fix_category": "رواتب"}, "category"),
        ({"fix_urgency": "مهم"}, "urgency"),
        ({"style": "gulf"}, "style"),
        ({"hard": "2"}, "hard"),
    ],
)
def test_invalid_label_raises(overrides, column):
    with pytest.raises(ValueError, match=f"invalid {column}"):
        apply_review([row(**overrides)])


def test_duplicate_id_raises():
    with pytest.raises(ValueError, match="duplicate id"):
        apply_review([row(), row(text="نص آخر")])


def test_duplicate_text_after_strip_raises():
    with pytest.raises(ValueError, match="duplicate text"):
        apply_review([row(), row(id="t002", text=" الراتب متأخر شهر ")])


def test_dropping_one_of_a_duplicate_pair_passes():
    rows = [row(), row(id="t002", text=" الراتب متأخر شهر ", drop="1")]
    assert len(apply_review(rows)) == 1


def test_all_problems_reported_together():
    rows = [row(category="رواتب"), row(id="t002", text="نص آخر", urgency="مهم")]
    with pytest.raises(ValueError) as exc:
        apply_review(rows)
    assert "t001" in str(exc.value) and "t002" in str(exc.value)


def test_write_frozen(tmp_path):
    rows = apply_review([row(), row(id="t002", text="خصموا، بدون سبب", hard="1")])
    csv_path, sha_path = tmp_path / "test.csv", tmp_path / "test.sha256"

    digest = write_frozen(rows, csv_path, sha_path)

    data = csv_path.read_bytes()
    assert not data.startswith(b"\xef\xbb\xbf")
    assert b"\r\n" not in data
    assert digest == hashlib.sha256(data).hexdigest()
    assert sha_path.read_text(encoding="utf-8") == f"{digest}  test.csv\n"
    with csv_path.open(encoding="utf-8", newline="") as f:
        assert list(csv.DictReader(f)) == rows

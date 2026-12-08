import pytest

from complaint_triage.baseline import (
    macro_f1_by_group,
    macro_f1_subset,
    make_pipeline,
    preprocess,
    read_verified_csv,
)

TEXTS = [
    "راتبي ما نزل هذا الشهر",
    "الراتب متأخر شهرين",
    "لم يصرف الراتب حتى الآن",
    "تأخير صرف الراتب الشهري",
    "رفضوا إجازتي السنوية",
    "الإجازة السنوية مرفوضة",
    "لم يعطوني إجازة مرضية",
    "طلب الإجازة مرفوض من المدير",
]
LABELS = ["الأجور"] * 4 + ["الإجازات"] * 4


def test_pipeline_fits_and_predicts():
    model = make_pipeline(C=1.0).fit(TEXTS, LABELS)
    pred = model.predict(["الراتب لم يصرف", "إجازة مرفوضة"])
    assert len(pred) == 2
    assert set(pred) <= set(LABELS)


def test_preprocess_normalizes_and_lowercases():
    assert preprocess("  راتب  الشركة   Salary ") == "راتب الشركه salary"


def test_style_helper_skips_f1_for_groups_under_30():
    groups = ["big"] * 30 + ["small"] * 29
    y = ["a", "b"] * 15 + ["a"] * 29
    result = macro_f1_by_group(y, y, groups)
    assert result == {"big": {"n": 30, "macro_f1": 1.0}, "small": {"n": 29}}


def test_macro_f1_subset_uses_only_masked_rows():
    y_true = ["a", "b", "a", "b"]
    y_pred = ["a", "b", "b", "a"]
    result = macro_f1_subset(y_true, y_pred, [True, True, False, False])
    assert result == {"n": 2, "macro_f1": 1.0}


def test_read_verified_csv_raises_on_mismatch(tmp_path):
    csv_path = tmp_path / "test.csv"
    csv_path.write_text("id,text\nt1,abc\n", encoding="utf-8")
    sha_path = tmp_path / "test.sha256"
    sha_path.write_text("0" * 64 + "  test.csv\n", encoding="utf-8")
    with pytest.raises(ValueError, match="does not match"):
        read_verified_csv(csv_path, sha_path)

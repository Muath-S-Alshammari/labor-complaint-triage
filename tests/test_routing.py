import json

import pytest

from complaint_triage.routing import Decision, load_thresholds, route, triage

THRESHOLDS = {"category": 0.7, "urgency": 0.9}
CONFIDENT = {
    "category": {"بيئة العمل": 0.95, "الأجور": 0.05},
    "urgency": {"متوسط": 0.97, "عاجل": 0.03},
}


def test_route_picks_top_label_and_its_probability():
    d = route({"عادي": 0.1, "عاجل": 0.7, "متوسط": 0.2}, threshold=0.5)
    assert d == Decision("عاجل", 0.7, False)


def test_route_sends_low_confidence_to_review():
    assert route({"a": 0.6, "b": 0.4}, threshold=0.9).needs_review


def test_route_accepts_confidence_equal_to_threshold():
    assert not route({"a": 0.75, "b": 0.25}, threshold=0.75).needs_review


def test_triage_accepts_confident_text_without_signal():
    t = triage("الراتب متأخر", CONFIDENT, THRESHOLDS)
    assert not t.needs_review
    assert t.safety_signals == []
    assert t.review_reasons == []


def test_triage_safety_signal_forces_review_without_changing_labels():
    t = triage("اليوم المدير لمسني بطريقة غير لائقه", CONFIDENT, THRESHOLDS)
    assert t.needs_review
    assert t.safety_signals == ["harassment"]
    assert t.review_reasons == ["safety_harassment"]
    assert t.decisions == {
        "category": Decision("بيئة العمل", 0.95, False),
        "urgency": Decision("متوسط", 0.97, False),
    }


def test_triage_lists_low_confidence_before_safety_reasons():
    probs = {"category": {"a": 0.6, "b": 0.4}, "urgency": {"c": 0.8, "d": 0.2}}
    t = triage("ضربني وصار حريق", probs, THRESHOLDS)
    assert t.review_reasons == [
        "low_confidence_category",
        "low_confidence_urgency",
        "safety_assault",
        "safety_fire_gas",
    ]


def test_load_thresholds_reads_each_target(tmp_path):
    path = tmp_path / "selective.json"
    data = {"targets": {"category": {"threshold": 0.74}, "urgency": {"threshold": 0.96}}}
    path.write_text(json.dumps(data), encoding="utf-8")
    assert load_thresholds(path) == {"category": pytest.approx(0.74), "urgency": pytest.approx(0.96)}

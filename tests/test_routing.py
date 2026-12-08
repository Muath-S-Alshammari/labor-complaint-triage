import json

import pytest

from complaint_triage.routing import Decision, load_thresholds, route


def test_route_picks_top_label_and_its_probability():
    d = route({"عادي": 0.1, "عاجل": 0.7, "متوسط": 0.2}, threshold=0.5)
    assert d == Decision("عاجل", 0.7, False)


def test_route_sends_low_confidence_to_review():
    assert route({"a": 0.6, "b": 0.4}, threshold=0.9).needs_review


def test_route_accepts_confidence_equal_to_threshold():
    assert not route({"a": 0.75, "b": 0.25}, threshold=0.75).needs_review


def test_load_thresholds_reads_each_target(tmp_path):
    path = tmp_path / "selective.json"
    data = {"targets": {"category": {"threshold": 0.74}, "urgency": {"threshold": 0.96}}}
    path.write_text(json.dumps(data), encoding="utf-8")
    assert load_thresholds(path) == {"category": pytest.approx(0.74), "urgency": pytest.approx(0.96)}

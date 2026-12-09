import pytest
from fastapi.testclient import TestClient

from complaint_triage.api import MAX_TEXT_CHARS, create_app

THRESHOLDS = {"category": 0.7, "urgency": 0.9}
CONFIDENT = {
    "category": {"الأجور": 0.95, "العقود": 0.05},
    "urgency": {"عاجل": 0.97, "عادي": 0.03},
}


class FakePredictor:
    device = "cpu"
    model_names = {"category": "fake/category", "urgency": "fake/urgency"}
    thresholds = THRESHOLDS

    def __init__(self, probs):
        self.probs = probs

    def predict_proba(self, text):
        return self.probs


def client(probs=CONFIDENT):
    return TestClient(create_app(FakePredictor(probs)))


def test_health():
    r = client().get("/health")
    assert r.status_code == 200
    assert r.json() == {
        "status": "ok",
        "device": "cpu",
        "models": FakePredictor.model_names,
        "thresholds": THRESHOLDS,
    }


def test_predict_returns_both_targets():
    r = client().post("/predict", json={"text": "لم أستلم راتبي"})
    assert r.status_code == 200
    assert r.json() == {
        "category": {"label": "الأجور", "confidence": 0.95, "needs_review": False},
        "urgency": {"label": "عاجل", "confidence": 0.97, "needs_review": False},
        "needs_review": False,
        "safety_signals": [],
        "review_reasons": [],
    }


def test_safety_signal_forces_review_and_keeps_labels():
    text = "اليوم المدير لمسني بطريقة غير لائقه"
    body = client().post("/predict", json={"text": text}).json()
    assert body == {
        "category": {"label": "الأجور", "confidence": 0.95, "needs_review": False},
        "urgency": {"label": "عاجل", "confidence": 0.97, "needs_review": False},
        "needs_review": True,
        "safety_signals": ["harassment"],
        "review_reasons": ["safety_harassment"],
    }


@pytest.mark.parametrize("text", ["", "   \n\t"])
def test_predict_rejects_empty_text(text):
    assert client().post("/predict", json={"text": text}).status_code == 422


def test_predict_accepts_max_length_and_rejects_longer():
    c = client()
    assert c.post("/predict", json={"text": "ا" * MAX_TEXT_CHARS}).status_code == 200
    assert c.post("/predict", json={"text": "ا" * (MAX_TEXT_CHARS + 1)}).status_code == 422


def test_validation_error_does_not_echo_text():
    text = "سري" * 1000
    r = client().post("/predict", json={"text": text})
    assert r.status_code == 422
    assert "سري" not in r.content.decode("utf-8")
    assert r.json() == {
        "detail": [
            {
                "loc": ["body", "text"],
                "msg": "String should have at most 2000 characters",
                "type": "string_too_long",
            }
        ]
    }


@pytest.mark.parametrize(
    ("target", "probs"),
    [
        ("category", {"الأجور": 0.6, "العقود": 0.4}),
        ("urgency", {"عاجل": 0.8, "عادي": 0.2}),
    ],
)
def test_needs_review_when_either_target_needs_review(target, probs):
    body = client({**CONFIDENT, target: probs}).post("/predict", json={"text": "نص"}).json()
    assert body[target]["needs_review"]
    other = "urgency" if target == "category" else "category"
    assert not body[other]["needs_review"]
    assert body["needs_review"]
    assert body["review_reasons"] == [f"low_confidence_{target}"]

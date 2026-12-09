import importlib.util
import sys
import types
from pathlib import Path

import pytest

from complaint_triage.safety import SAFETY_TERMS

gr = pytest.importorskip("gradio")

APP = Path(__file__).resolve().parent.parent / "demo" / "app.py"
THRESHOLDS = {"category": 0.7, "urgency": 0.9}
CONFIDENT = {
    "category": {"الأجور": 0.95, "العقود": 0.05},
    "urgency": {"عاجل": 0.97, "عادي": 0.03},
}


def load_app():
    spec = importlib.util.spec_from_file_location("demo_app", APP)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


app = load_app()


class FakePredictor:
    def __init__(self, probs=CONFIDENT, error=None):
        self.probs = probs
        self.error = error
        self.calls = []

    def predict_proba(self, text):
        self.calls.append(text)
        if self.error:
            raise self.error
        return self.probs


def test_classify_returns_labels():
    fake = FakePredictor()
    text = next(iter(app.SAMPLES.values()))
    out = app.classify(text, fake.predict_proba, THRESHOLDS)
    assert fake.calls == [text]
    assert '<p class="ct-label">الأجور</p>' in out
    assert '<span class="ct-tag ct-tag-urgent">عاجل</span>' in out
    assert 'الثقة <bdi dir="ltr">95.0%</bdi> · حد القبول <bdi dir="ltr">70.0%</bdi>' in out
    assert 'الثقة <bdi dir="ltr">97.0%</bdi> · حد القبول <bdi dir="ltr">90.0%</bdi>' in out
    assert "<strong>توجيه تلقائي</strong>" in out
    assert "مراجعة بشرية" not in out
    # Bar width and threshold marker are at the confidence and threshold.
    assert 'style="width: 95.0%"' in out
    assert 'style="inset-inline-start: 70.0%"' in out


def test_needs_review_below_threshold():
    fake = FakePredictor({**CONFIDENT, "urgency": {"عاجل": 0.8, "عادي": 0.2}})
    out = app.classify("نص", fake.predict_proba, THRESHOLDS)
    assert "<strong>تحويل إلى مراجعة بشرية</strong>" in out
    assert "الثقة أقل من حد القبول في درجة الاستعجال." in out
    assert "توجيه تلقائي" not in out
    assert out.count("ct-fill-low") == 1


def test_safety_signal_banner_names_concepts_and_keeps_labels():
    fake = FakePredictor()
    out = app.classify("اليوم المدير لمسني وضربني", fake.predict_proba, THRESHOLDS)
    assert "<strong>تحويل إلى مراجعة بشرية</strong>" in out
    assert "لأنها تحتوي على مؤشرات سلامة: تحرش، اعتداء." in out
    assert "حد القبول في" not in out
    assert "توجيه تلقائي" not in out
    # Labels and confidence bars stay as the models decided.
    assert '<p class="ct-label">الأجور</p>' in out
    assert '<span class="ct-tag ct-tag-urgent">عاجل</span>' in out
    assert "ct-fill-low" not in out


def test_safety_and_low_confidence_reasons_both_shown():
    fake = FakePredictor({**CONFIDENT, "category": {"الأجور": 0.6, "العقود": 0.4}})
    out = app.classify("صار حريق في السكن", fake.predict_proba, THRESHOLDS)
    assert "مؤشرات سلامة: حريق أو غاز." in out
    assert "الثقة أقل من حد القبول في الفئة." in out


def test_every_safety_concept_has_an_arabic_name():
    assert set(app.SAFETY_NAMES) == set(SAFETY_TERMS)


def test_label_is_escaped():
    fake = FakePredictor({**CONFIDENT, "category": {"<b>x</b>": 0.9}})
    out = app.classify("نص", fake.predict_proba, THRESHOLDS)
    assert "&lt;b&gt;x&lt;/b&gt;" in out
    assert "<b>x</b>" not in out


@pytest.mark.parametrize("text", ["", "   \n\t", None])
def test_empty_input_does_not_call_model(text):
    fake = FakePredictor()
    out = app.classify(text, fake.predict_proba, THRESHOLDS)
    assert app.EMPTY_MESSAGE in out
    assert "ct-card" not in out
    assert fake.calls == []


def test_too_long_input_does_not_call_model():
    fake = FakePredictor()
    out = app.classify("ا" * 2001, fake.predict_proba, THRESHOLDS)
    assert "2000" in out
    assert fake.calls == []


def test_prediction_error_shows_arabic_banner(caplog):
    fake = FakePredictor(error=RuntimeError("worker crashed"))
    text = next(iter(app.SAMPLES.values()))
    out = app.classify(text, fake.predict_proba, THRESHOLDS)
    assert fake.calls == [text]
    assert 'class="ct-banner ct-banner-error" role="alert"' in out
    assert app.ERROR_MESSAGE in out
    assert "ct-card" not in out
    assert "worker crashed" not in out
    assert "worker crashed" in caplog.text
    assert text not in caplog.text


def test_load_predictor_runs_on_cpu(monkeypatch):
    calls = []
    fake = types.ModuleType("complaint_triage.predictor")
    fake.AraBERTPredictor = lambda *args, **kwargs: calls.append((args, kwargs))
    monkeypatch.setitem(sys.modules, "complaint_triage.predictor", fake)
    monkeypatch.setenv("MODELS_DIR", "models")
    app.load_predictor()
    assert calls == [((None,), {"device": "cpu"})]


def test_launch_options():
    options = app.LAUNCH_OPTIONS
    assert options["run_history"] is False
    assert options["ssr_mode"] is False
    assert options["footer_links"] == []
    assert options["theme"] is app.THEME
    assert options["css"] == app.CSS


def test_page_has_disclaimer_limit_samples_and_empty_state():
    blocks = list(app.build_demo(lambda text: text).blocks.values())
    page = " ".join(b.value for b in blocks if isinstance(b, gr.HTML))
    assert "Research prototype on synthetic data. Not an official HRSD system." in page
    assert "ليس نظامًا رسميًا" in page
    # Guidance only before the first run: no numbers on the page yet.
    assert app.GUIDANCE in page
    assert "%" not in page
    [textbox] = [b for b in blocks if isinstance(b, gr.Textbox)]
    assert textbox.max_length == 2000
    assert textbox.rtl
    [dataset] = [b for b in blocks if isinstance(b, gr.Dataset)]
    assert len(dataset.samples) == 4

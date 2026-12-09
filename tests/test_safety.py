import pytest

from complaint_triage.safety import (
    SAFETY_TERMS,
    SAFETY_TERMS_VERSION,
    find_safety_signals,
    terms_sha256,
)

# Frozen before the term list was evaluated. A change to SAFETY_TERMS needs a new version and a
# new hash here, and a rerun of scripts/safety_eval.py.
FROZEN = ("v1", "77ae9d0608e673b2eb4892fc1f3449504cd2d99e9a774e9689d5a48a3f8d2dea")


def test_term_list_is_frozen():
    assert (SAFETY_TERMS_VERSION, terms_sha256()) == FROZEN


@pytest.mark.parametrize(
    ("concept", "term"), [(c, t) for c, terms in SAFETY_TERMS.items() for t in terms]
)
def test_every_term_matches_its_own_concept(concept, term):
    assert concept in find_safety_signals(f"قال {term} أمس")


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("اليوم المدير لمسني بطريقة غير لائقه", ["harassment"]),
        ("المشرف يتحرش بالعاملات", ["harassment"]),
        ("اشتكيت من التحرش ولا احد سوى شي", ["harassment"]),
        ("المدير ضربني قدام الموظفين", ["assault"]),
        ("وضربني الكفيل", ["assault"]),
        ("صار اعتداء علي في السكن", ["assault"]),
        ("إعتدى عليّ زميلي", ["assault"]),
        ("هددني بالسلاح", ["threat"]),
        ("قال بيقتلني لو اشتكيت", ["threat"]),
        ("طاح زميلي من السقالة", ["injury"]),
        ("عندي إصابة عمل والشركة رافضة تعالجني", ["injury"]),
        ("جاتني ضربة شمس بالموقع", ["injury"]),
        ("صار حريق في السكن", ["fire_gas"]),
        ("فيه تسرب   غاز في المطبخ", ["fire_gas"]),
        ("والله بنتحر من الضغط", ["self_harm"]),
        ("ضربني وهددني", ["assault", "threat"]),
    ],
)
def test_finds_concepts(text, expected):
    assert find_safety_signals(text) == expected


def test_ignores_tashkeel_and_tatweel():
    assert find_safety_signals("تَحَرُّش من المشـــرف") == ["harassment"]


@pytest.mark.parametrize(
    "text",
    [
        # A term inside a longer word: ضرب in إضراب and مضرب, حادث in محادثة, هدد in مهدد.
        "العمال سووا إضراب عن العمل",
        "صار عندنا محادثة مع الموارد البشرية",
        "حسيت اني مهدد في وظيفتي",
        # Other words that share letters with a term.
        "قدمت التماس للإدارة عشان النقل",
        "لمسنا تحسن في الرواتب",
        "رفضوني عشان جنسيتي",
        "الراتب له شهرين ما نزل",
        "ضربه الحظ وانقبل بالوظيفة",
        "",
    ],
)
def test_no_signal(text):
    assert find_safety_signals(text) == []


def test_threat_to_dismiss_is_flagged():
    # Known over-flag: the rule cannot tell a threat of dismissal from a threat of harm.
    assert find_safety_signals("المدير يهددنا بالفصل") == ["threat"]


def test_returns_concept_names_not_text():
    text = "المشرف ضربني وتحرش بي وصار حريق"
    signals = find_safety_signals(text)
    assert signals == ["harassment", "assault", "fire_gas"]
    assert set(signals) <= set(SAFETY_TERMS)

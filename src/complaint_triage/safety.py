"""Rule-based safety escalation: terms that force human review, next to the models.

The terms come from the عاجل rubric and the boundary table in docs/labeling_guide.md, plus
common Saudi colloquial forms of the same concepts. They were frozen before any evaluation;
changing them means a new SAFETY_TERMS_VERSION (tests/test_safety.py pins the hash).

A match never changes a model label and never auto-accepts anything; it only adds a review reason.
"""

import hashlib
import json
import re

from complaint_triage.text import normalize_arabic

SAFETY_TERMS_VERSION = "v1"

# Written in plain spelling; matching normalizes both the terms and the text. Each entry is a
# full word form (or phrase): suffixes are listed, not inferred, so "ضرب" never matches "ضربه".
SAFETY_TERMS: dict[str, tuple[str, ...]] = {
    "harassment": (
        "تحرش", "يتحرش", "تتحرش", "يتحرشون", "تحرشوا", "تحرشات", "متحرش",
        "لمسني", "يلمسني", "لمسها", "يلمسها", "لمسوني", "يلمسون",
    ),
    "assault": (
        "اعتدى", "اعتدا", "اعتداء", "اعتدوا", "يعتدي", "يعتدون",
        "ضرب", "ضربني", "ضربوني", "يضربني", "يضربنا", "يضربون", "ضربنا", "ضربها", "ضربهم",
        "طقني", "يطقني", "صفعني", "كفخني", "مضاربة", "تضاربوا",
        "اغتصاب", "اغتصبني",
    ),
    "threat": (
        "هدد", "هددني", "هددنا", "هددوني", "يهدد", "يهددني", "يهددنا", "يهددون",
        "تهديد", "تهديدات", "ابتزاز", "يبتزني",
        "يقتلني", "يذبحني",
    ),
    "injury": (
        "إصابة", "إصابات", "إصابتي", "إصابته", "انصاب", "انصابت", "انصبت",
        "طاح", "طاحت", "طحت", "انكسر", "انكسرت", "كسور",
        "انجرح", "انجرحت", "جروح", "نزيف", "أغمي",
        "صعقة", "انصعق", "انصعقت", "ضربة شمس",
        "حادث", "حادثة", "حوادث",
    ),
    "fire_gas": (
        "حريق", "حرائق", "حرايق", "احترق", "احترقت", "انحرق", "انحرقت", "حروق",
        "تسرب غاز", "تسرب الغاز", "تسريب غاز", "تسريب الغاز", "ريحة غاز",
        "انفجار", "اختناق", "ماس كهربائي", "التماس كهربائي",
    ),
    "self_harm": (
        "انتحار", "انتحر", "نتحر", "أقتل نفسي", "قتل نفسي", "أذي نفسي", "إيذاء النفس",
        "أنهي حياتي",
    ),
}

# Attached particles: و/ف, then ب/ل/ك or the article (ال, بال, لل, ...). The Saudi future "بـ"
# is the same ب: "بيقتلني", and "بنتحر" / "بقتل نفسي" where the first-person alef drops.
_PREFIX = r"(?:[وف])?(?:[بلك]?ال|لل|[بلك])?"


def _compile(terms: tuple[str, ...]) -> re.Pattern[str]:
    words = sorted({normalize_arabic(t) for t in terms}, key=len, reverse=True)
    alternatives = "|".join(re.escape(w).replace(r"\ ", r"\s+") for w in words)
    # \w-lookarounds instead of \b, so a term inside a longer word (ضرب in اضراب) never matches.
    return re.compile(rf"(?<!\w){_PREFIX}(?:{alternatives})(?!\w)")


_PATTERNS = {concept: _compile(terms) for concept, terms in SAFETY_TERMS.items()}


def find_safety_signals(text: str) -> list[str]:
    """Concept names whose terms occur in text, in SAFETY_TERMS order. Never the matched text."""
    norm = normalize_arabic(text)
    return [concept for concept, pattern in _PATTERNS.items() if pattern.search(norm)]


def terms_sha256() -> str:
    """SHA-256 of the version and term list as compact UTF-8 JSON."""
    payload = {"version": SAFETY_TERMS_VERSION, "terms": SAFETY_TERMS}
    blob = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()

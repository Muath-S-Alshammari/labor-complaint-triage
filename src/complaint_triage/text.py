import unicodedata

_REMOVE = dict.fromkeys([*range(0x064B, 0x0653), 0x0640])
_UNIFY = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ى": "ي", "ة": "ه"})


def normalize_arabic(text: str) -> str:
    """Normalize Arabic text for matching and modeling.

    Rules:
    - Apply Unicode NFC first.
    - Remove tashkeel (U+064B-U+0652) and tatweel (U+0640).
    - Map أ إ آ to ا.
    - Map ى to ي.
    - Map ة to ه.
    - Collapse repeated whitespace to one space and strip.
    """
    # NFC turns decomposed forms like alef + U+0653 into آ so _UNIFY can map them.
    text = unicodedata.normalize("NFC", text)
    text = text.translate(_REMOVE)
    text = text.translate(_UNIFY)
    return " ".join(text.split())

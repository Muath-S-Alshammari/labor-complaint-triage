from complaint_triage.text import normalize_arabic


def test_removes_tashkeel():
    # Every code point in U+064B-U+0652 placed after a base letter.
    marks = "".join(chr(cp) for cp in range(0x064B, 0x0653))
    assert normalize_arabic("ب" + marks) == "ب"


def test_removes_tashkeel_in_word():
    assert normalize_arabic("رَاتِب") == "راتب"


def test_removes_tatweel():
    assert normalize_arabic("راتــــب") == "راتب"


def test_maps_alef_hamza_above():
    assert normalize_arabic("أجر") == "اجر"


def test_maps_alef_hamza_below():
    assert normalize_arabic("إذن") == "اذن"


def test_maps_alef_madda():
    assert normalize_arabic("آخر") == "اخر"


def test_maps_decomposed_alef_madda():
    assert normalize_arabic("آخر") == "اخر"


def test_maps_alef_maqsura_to_yaa():
    assert normalize_arabic("مستشفى") == "مستشفي"


def test_maps_taa_marbuta_to_haa():
    assert normalize_arabic("شركة") == "شركه"


def test_collapses_whitespace():
    assert normalize_arabic("لم   يتم\t\nالدفع") == "لم يتم الدفع"


def test_strips_edges():
    assert normalize_arabic("  راتب  ") == "راتب"


def test_idempotent():
    x = "  لَمْ   أَستلمْ  راتــب   شَهرِ\tإجازةٍ آخِر في المستشفى  "
    once = normalize_arabic(x)
    assert normalize_arabic(once) == once

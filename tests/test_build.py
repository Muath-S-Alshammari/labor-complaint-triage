import hashlib

import pytest

from complaint_triage.build import dedup, max_similarity_to_test, verify_sha256


def record(text: str, category: str = "الأجور", urgency: str = "متوسط") -> dict[str, str]:
    return {"text": text, "category": category, "urgency": urgency, "source": "s"}


def write_pair(tmp_path, data: bytes):
    csv_path, sha_path = tmp_path / "test.csv", tmp_path / "test.sha256"
    csv_path.write_bytes(data)
    sha_path.write_text(f"{hashlib.sha256(data).hexdigest()}  test.csv\n", encoding="utf-8")
    return csv_path, sha_path


def test_verify_sha256_match_returns_digest(tmp_path):
    csv_path, sha_path = write_pair(tmp_path, b"id,text\nt1,a\n")
    assert verify_sha256(csv_path, sha_path) == hashlib.sha256(b"id,text\nt1,a\n").hexdigest()


def test_verify_sha256_changed_byte_raises(tmp_path):
    csv_path, sha_path = write_pair(tmp_path, b"id,text\nt1,a\n")
    csv_path.write_bytes(b"id,text\nt1,b\n")
    with pytest.raises(ValueError, match="does not match"):
        verify_sha256(csv_path, sha_path)


def test_dedup_removes_whitespace_variant():
    kept, removed = dedup([record("نص"), record(" نص "), record("آخر")])
    assert [r["text"] for r in kept] == ["نص", "آخر"]
    assert [r["text"] for r in removed] == [" نص "]


@pytest.mark.parametrize("overrides", [{"category": "العقود"}, {"urgency": "عاجل"}])
def test_dedup_conflicting_labels_raise(overrides):
    with pytest.raises(ValueError, match="Conflicting labels"):
        dedup([record("نص"), record("نص", **overrides)])


def test_max_similarity_to_test():
    test = ["رفضوا إجازتي السنوية بدون سبب", "الراتب متأخر ثلاث شهور والشركة ما ترد علي"]
    train = ["الراتب متأخر ثلاث شهور والشركة ما ترد", "المكيف خربان في المكتب من أسبوع"]
    scores, nearest = max_similarity_to_test(train, test)
    assert scores[0] > 0.8 and nearest[0] == 1
    assert scores[1] < 0.5

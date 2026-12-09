"""Check the running Docker container: one valid prediction, and a too-long text rejected.

Runs inside the container (CI pipes it to `docker exec -i <name> python -`), where
complaint_triage is importable and the API listens on 127.0.0.1:8000.
"""

import json
import urllib.error
import urllib.request

from complaint_triage.api import MAX_TEXT_CHARS
from complaint_triage.labels import CATEGORIES, URGENCIES

URL = "http://127.0.0.1:8000/predict"
COMPLAINT = "الشركة خصمت نص راتبي هالشهر بدون أي إنذار ولا سبب مكتوب، ولما راجعت الموارد البشرية قالوا ما عندهم علم"
LONG_PHRASE = "أعمل في المصنع منذ خمس سنوات ولم أستلم بدل السكن "


def post(text: str) -> tuple[int, dict]:
    req = urllib.request.Request(
        URL,
        data=json.dumps({"text": text}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def main() -> None:
    status, out = post(COMPLAINT)
    assert status == 200, (status, out)
    assert out["category"]["label"] in CATEGORIES, out
    assert out["urgency"]["label"] in URGENCIES, out
    for flag in (out["category"]["needs_review"], out["urgency"]["needs_review"], out["needs_review"]):
        assert isinstance(flag, bool), out
    print("predict ok:", json.dumps(out, ensure_ascii=False))

    long_text = (LONG_PHRASE * (MAX_TEXT_CHARS // len(LONG_PHRASE) + 1))[: MAX_TEXT_CHARS + 1]
    assert len(long_text) == MAX_TEXT_CHARS + 1
    status, out = post(long_text)
    assert status == 422, (status, out)
    # Re-serialized without escapes, so an echo is found whatever escaping the server used.
    assert LONG_PHRASE.strip() not in json.dumps(out, ensure_ascii=False), "422 echoes the text"
    print("too-long text: 422 without echo")


if __name__ == "__main__":
    main()

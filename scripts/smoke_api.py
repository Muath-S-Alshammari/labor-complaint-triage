"""Smoke test of the real API: load the AraBERT models and post three complaints.

Needs the train dependency group: uv run --group train python scripts/smoke_api.py
"""

import json
import sys

from fastapi.testclient import TestClient

from complaint_triage.api import create_default_app

COMPLAINTS = [
    "صار لي ثلاثة أشهر ما استلمت راتبي والشركة كل ما سألتهم قالوا الأسبوع الجاي",
    "طلبت إجازتي السنوية بعد سنتين شغل بدون إجازة والمدير رفض بدون سبب",
    "تسرب غاز في المستودع اليوم وتعب اثنين من الزملاء والمشرف يبينا نكمل الشغل",
]


def main() -> None:
    client = TestClient(create_default_app())
    print(json.dumps(client.get("/health").json(), indent=2, ensure_ascii=False))
    for text in COMPLAINTS:
        r = client.post("/predict", json={"text": text})
        r.raise_for_status()
        print(text)
        print(json.dumps(r.json(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    # The Windows console defaults to cp1252, which cannot encode Arabic.
    sys.stdout.reconfigure(encoding="utf-8")
    main()

"""Allowed label values (see docs/labeling_guide.md) and where each target's model is published."""

CATEGORIES = ("الأجور", "بيئة العمل", "العقود", "التوظيف", "الإجازات")
URGENCIES = ("عاجل", "متوسط", "عادي")
STYLES = ("saudi_colloquial", "msa", "non_native", "code_mixed")

GITHUB_URL = "https://github.com/Muath-S-Alshammari/labor-complaint-triage"
HUB_NAMESPACE = "Muath-S-Alshammari"


def repo_id(target: str) -> str:
    return f"{HUB_NAMESPACE}/labor-complaint-triage-arabert-{target}"

"""Reproduction of the v1 prototype data: hand-written rows, template generator, split."""

import csv
import random
from pathlib import Path

from sklearn.model_selection import train_test_split

Row = tuple[str, str]

# Copied verbatim from cell 4 of notebooks/v1_prototype.ipynb.
BASE_EXAMPLES = {
    "الأجور": [
        "الراتب تأخر {num} أيام وهذا مخالف",
        "تم خصم {amount} ريال من مستحقاتي ظلم",
        "لم ينزل الراتب في حسابي حتى الان",
        "تلاعب في حسبة الاوفر تايم والساعات الإضافية",
        "ما استلمت بدل السكن لشهر {month}",
    ],
    "بيئة العمل": [
        "المكيفات خربانة والحرارة {degree} في المكتب",
        "مديري يصرخ علي ويهينني أمام الزملاء",
        "لا يوجد خصوصية، الكاميرات فوق راسي طول الوقت",
        "المكان غير نظيف وفيه روائح {smell}",
        "زميلي يتحرش بي لفظياً وقدمت شكوى ولا حياة لمن تنادي",
    ],
    "العقود": [
        "تم تجديد عقدي براتب أقل دون موافقتي",
        "الشركة ترفض اعطائي نسخة من العقد الموقع",
        "غيروا المسمى الوظيفي في العقد فجأة",
        "أجبروني أوقع استقالة عشان يعطوني مستحقاتي",
        "العقد الإلكتروني في منصة قوى يختلف عن الورقي",
        "تم فصلي تعسفياً قبل انتهاء مدة العقد",
        "بنود العقد تغيرت دون إشعار مسبق",
    ],
    "التوظيف": [
        "قدمت على وظيفة ورفضوني لاني لست {nationality}",
        "الإعلان الوظيفي كان وهمي والمقابلة شكلية",
        "طلبوا مني فلوس عشان التوظيف",
        "الوظيفة راحت لولد المدير واسطـة",
        "الشروط في الاعلان تعجيزية ومخالفة للنظام",
        "رفضوا توظيفي لأني من سكان منطقة معينة",
    ],
    "الإجازات": [
        "رفضوا إجازتي السنوية وعندي ظروف {reason}",
        "خصموا أيام الغياب من رصيد إجازاتي",
        "ما خلوني آخذ إجازة زواج",
        "رصيدي في النظام {days} يوم لكن الواقع صفر",
        "أجبروني أداوم في إجازة العيد بدون تعويض",
    ],
}

FILLERS = {
    "num": [str(i) for i in range(1, 60)],
    "amount": [str(i) for i in range(500, 5000, 100)],
    "month": ["يناير", "رمضان", "شوال", "الماضي"],
    "degree": ["عالية", "لا تطاق", "40 درجة"],
    "smell": ["كريهة", "دخان", "طبخ"],
    "nationality": ["سعودي", "أجنبي", "ابن البلد"],
    "reason": ["قاهرة", "صحية", "عائلية"],
    "days": [str(i) for i in range(1, 30)],
}

PER_CATEGORY = 250


def load_handwritten(path: Path) -> list[Row]:
    with path.open(encoding="utf-8", newline="") as f:
        return [(r["text"], r["label"]) for r in csv.DictReader(f)]


def generate_v1_templates(seed: int) -> list[Row]:
    # Same call order as the notebook so a seeded run matches a seeded notebook run.
    rng = random.Random(seed)
    rows = []
    for label, templates in BASE_EXAMPLES.items():
        for _ in range(PER_CATEGORY):
            text = rng.choice(templates)
            for key, values in FILLERS.items():
                if "{" + key + "}" in text:
                    text = text.replace("{" + key + "}", rng.choice(values))
            rows.append((text, label))
    return rows


def v1_split(rows: list[Row]) -> tuple[list[Row], list[Row]]:
    labels = [label for _, label in rows]
    train, test = train_test_split(rows, test_size=0.2, random_state=42, stratify=labels)
    return train, test

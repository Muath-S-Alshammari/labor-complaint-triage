"""Training set construction: test set integrity, exact dedup, similarity to the test set."""

import hashlib
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

Record = dict[str, str]


def verify_sha256(csv_path: Path, sha_path: Path) -> str:
    """Return the file's SHA-256, or raise ValueError if it differs from the sha256sum file."""
    expected = sha_path.read_text(encoding="utf-8").split()[0]
    actual = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError(f"{csv_path.name}: sha256 {actual} does not match {sha_path.name}")
    return actual


def dedup(rows: list[Record]) -> tuple[list[Record], list[Record]]:
    """Keep the first row per text (after strip); return (kept, removed).

    Raises ValueError if the same text has a different category or urgency.
    """
    seen: dict[str, Record] = {}
    kept: list[Record] = []
    removed: list[Record] = []
    for row in rows:
        key = row["text"].strip()
        first = seen.get(key)
        if first is None:
            seen[key] = row
            kept.append(row)
        elif (first["category"], first["urgency"]) != (row["category"], row["urgency"]):
            raise ValueError(f"Conflicting labels for text: {key!r}")
        else:
            removed.append(row)
    return kept, removed


def max_similarity_to_test(
    train_texts: list[str], test_texts: list[str]
) -> tuple[list[float], list[int]]:
    """Per train text: highest char n-gram TF-IDF cosine to any test text, and that text's index.

    Same vectorizer settings as scripts/near_dup_check.py.
    """
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
    vectorizer.fit(train_texts + test_texts)
    sim = cosine_similarity(vectorizer.transform(train_texts), vectorizer.transform(test_texts))
    return sim.max(axis=1).tolist(), sim.argmax(axis=1).tolist()

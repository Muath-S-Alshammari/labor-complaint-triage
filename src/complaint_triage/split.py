"""Train/test split that removes exact duplicate texts before splitting."""

from sklearn.model_selection import train_test_split

Row = tuple[str, str]


def _dedupe(rows: list[Row]) -> list[Row]:
    """Return one row per distinct text (after strip), in first-seen order.

    Raises ValueError if the same text appears with different labels.
    """
    seen: dict[str, str] = {}
    unique: list[Row] = []
    for text, label in rows:
        key = text.strip()
        if key in seen:
            if seen[key] != label:
                raise ValueError(f"Conflicting labels for text: {key!r}")
            continue
        seen[key] = label
        unique.append((text, label))
    return unique


def dedup_split(
    rows: list[Row], test_size: float = 0.2, seed: int = 42
) -> tuple[list[Row], list[Row]]:
    unique = _dedupe(rows)
    labels = [label for _, label in unique]
    train, test = train_test_split(
        unique, test_size=test_size, random_state=seed, stratify=labels
    )
    return train, test

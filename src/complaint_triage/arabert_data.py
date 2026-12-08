"""Torch-free data helpers for AraBERT fine-tuning."""

from collections import Counter

from sklearn.model_selection import train_test_split


def label_maps(labels: tuple[str, ...]) -> tuple[dict[str, int], dict[int, str]]:
    """(label2id, id2label), with ids in the order of the labels tuple."""
    label2id = {label: i for i, label in enumerate(labels)}
    return label2id, {i: label for label, i in label2id.items()}


def stratified_split(
    rows: list[dict[str, str]], target: str, val_size: float, seed: int
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """(train, val), stratified on the target column."""
    train, val = train_test_split(
        rows, test_size=val_size, stratify=[r[target] for r in rows], random_state=seed
    )
    return train, val


def balanced_class_weights(y: list[str], labels: tuple[str, ...]) -> list[float]:
    """n_samples / (n_classes * count) per label, in label order.

    Same formula as scikit-learn's class_weight="balanced" used by the baseline.
    """
    counts = Counter(y)
    if set(counts) != set(labels):
        raise ValueError(f"labels in y {sorted(counts)} do not match {sorted(labels)}")
    return [len(y) / (len(labels) * counts[label]) for label in labels]

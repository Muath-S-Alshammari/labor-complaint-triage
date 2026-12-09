"""Torch-free routing: top label, confidence and whether a human should review it."""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

# Longest complaint the API and the demo accept.
MAX_TEXT_CHARS = 2000


@dataclass(frozen=True)
class Decision:
    label: str
    confidence: float
    needs_review: bool


def load_thresholds(path: Path) -> dict[str, float]:
    """Per-target thresholds from results/selective.json."""
    data = json.loads(path.read_text(encoding="utf-8"))
    return {target: float(t["threshold"]) for target, t in data["targets"].items()}


def route(probs: Mapping[str, float], threshold: float) -> Decision:
    """Top label and its probability; review when the probability is below the threshold.

    A probability equal to the threshold is accepted, as in scripts/selective_prediction.py.
    """
    label = max(probs, key=probs.__getitem__)
    confidence = float(probs[label])
    return Decision(label, confidence, confidence < threshold)

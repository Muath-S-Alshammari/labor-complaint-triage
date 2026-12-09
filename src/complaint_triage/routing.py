"""Torch-free routing: top label, confidence and whether a human should review it."""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from complaint_triage.safety import find_safety_signals

# Longest complaint the API and the demo accept.
MAX_TEXT_CHARS = 2000
TARGETS = ("category", "urgency")


@dataclass(frozen=True)
class Decision:
    label: str
    confidence: float
    needs_review: bool


@dataclass(frozen=True)
class Triage:
    """Both model decisions, the safety concepts found, and why the complaint goes to review."""

    decisions: dict[str, Decision]
    safety_signals: list[str]
    review_reasons: list[str]

    @property
    def needs_review(self) -> bool:
        return bool(self.review_reasons)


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


def triage(
    text: str, probs: Mapping[str, Mapping[str, float]], thresholds: Mapping[str, float]
) -> Triage:
    """Review if either model is below its threshold or the text has a safety signal.

    The safety rule only adds review reasons: the model labels and their per-target
    needs_review stay as the models and thresholds decided.
    """
    decisions = {t: route(probs[t], thresholds[t]) for t in TARGETS}
    signals = find_safety_signals(text)
    reasons = [f"low_confidence_{t}" for t, d in decisions.items() if d.needs_review]
    reasons += [f"safety_{s}" for s in signals]
    return Triage(decisions, signals, reasons)

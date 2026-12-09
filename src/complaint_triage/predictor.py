"""AraBERT predictor. The only module that imports torch and transformers.

Needs the train dependency group.
"""

import json
import os
from collections.abc import Mapping
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from complaint_triage.labels import CATEGORIES, URGENCIES
from complaint_triage.routing import load_thresholds

SELECTIVE_JSON = Path("results") / "selective.json"
TARGETS = {"category": CATEGORIES, "urgency": URGENCIES}


class AraBERTPredictor:
    def __init__(
        self, sources: Mapping[str, str] | None = None, device: str | None = None
    ) -> None:
        """sources: a local folder or Hub repo id for each target; default from the environment.

        device: "cpu" or "cuda"; default cuda when torch reports it available.
        """
        models_dir = Path(os.environ.get("MODELS_DIR", "models"))
        self.thresholds = load_thresholds(SELECTIVE_JSON)
        # Truncate the same way as during training and threshold selection.
        self.max_length = json.loads(SELECTIVE_JSON.read_text(encoding="utf-8"))["max_length"]
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model_names = {}
        self._tokenizers = {}
        self._models = {}
        for target, labels in TARGETS.items():
            # A local folder or a Hub repo id; from_pretrained accepts both.
            source = sources[target] if sources else os.environ.get(
                f"{target.upper()}_MODEL", (models_dir / f"arabert_{target}").as_posix()
            )
            # Same reason as in train_arabert.py: no Hub kernels.
            model = AutoModelForSequenceClassification.from_pretrained(
                source, use_kernels=False, dtype=torch.float32
            )
            if set(model.config.id2label.values()) != set(labels):
                raise ValueError(f"{source} labels {model.config.id2label} do not match {labels}")
            self._models[target] = model.to(self.device).eval()
            self._tokenizers[target] = AutoTokenizer.from_pretrained(source)
            self.model_names[target] = source

    def predict_proba(self, text: str) -> dict[str, dict[str, float]]:
        """Per target, the softmax probability of each label."""
        out = {}
        with torch.inference_mode():
            for target, model in self._models.items():
                enc = self._tokenizers[target](
                    text, truncation=True, max_length=self.max_length, return_tensors="pt"
                ).to(self.device)
                probs = model(**enc).logits.double().softmax(dim=-1)[0].cpu().tolist()
                out[target] = {model.config.id2label[i]: p for i, p in enumerate(probs)}
        return out

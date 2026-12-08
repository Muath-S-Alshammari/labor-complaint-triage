"""AraBERT predictor. The only module that imports torch and transformers.

Needs the train dependency group.
"""

import json
import os
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from complaint_triage.labels import CATEGORIES, URGENCIES
from complaint_triage.routing import load_thresholds

SELECTIVE_JSON = Path("results") / "selective.json"
TARGETS = {"category": CATEGORIES, "urgency": URGENCIES}


class AraBERTPredictor:
    def __init__(self) -> None:
        models_dir = Path(os.environ.get("MODELS_DIR", "models"))
        self.thresholds = load_thresholds(SELECTIVE_JSON)
        # Truncate the same way as during training and threshold selection.
        self.max_length = json.loads(SELECTIVE_JSON.read_text(encoding="utf-8"))["max_length"]
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model_names = {}
        self._tokenizers = {}
        self._models = {}
        for target, labels in TARGETS.items():
            model_dir = models_dir / f"arabert_{target}"
            # Same reason as in train_arabert.py: no Hub kernels.
            model = AutoModelForSequenceClassification.from_pretrained(
                model_dir, use_kernels=False, dtype=torch.float32
            )
            if set(model.config.id2label.values()) != set(labels):
                raise ValueError(f"{model_dir} labels {model.config.id2label} do not match {labels}")
            self._models[target] = model.to(self.device).eval()
            self._tokenizers[target] = AutoTokenizer.from_pretrained(model_dir)
            self.model_names[target] = model_dir.as_posix()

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

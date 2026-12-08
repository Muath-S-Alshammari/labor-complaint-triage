"""Fine-tune AraBERT for category and urgency; write results/arabert.json.

Needs the train dependency group: uv run --group train python scripts/train_arabert.py
"""

import csv
import json
import shutil
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import transformers
from huggingface_hub import HfApi
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    set_seed,
)

from complaint_triage.arabert_data import (
    balanced_class_weights,
    label_maps,
    stratified_split,
)
from complaint_triage.baseline import (
    macro_f1_by_group,
    macro_f1_subset,
    read_verified_csv,
)
from complaint_triage.labels import CATEGORIES, URGENCIES

ROOT = Path(__file__).resolve().parent.parent
TEST_CSV = ROOT / "data" / "test" / "test_v1.csv"
TEST_SHA = ROOT / "data" / "test" / "test_v1.sha256"
TRAIN_CSV = ROOT / "data" / "processed" / "train.csv"
MODELS_DIR = ROOT / "models"
RUNS_DIR = MODELS_DIR / "arabert_runs"
OUT_JSON = ROOT / "results" / "arabert.json"
TARGETS = {"category": CATEGORIES, "urgency": URGENCIES}

MODEL_NAME = "aubmindlab/bert-base-arabertv02"
HPARAMS = {
    "max_length": 128,
    "batch_size": 16,
    "eval_batch_size": 64,
    "learning_rate": 2e-5,
    "weight_decay": 0.01,
    "warmup_ratio": 0.1,
    "max_epochs": 10,
    "max_epochs_note": (
        "Raised from 6 to 10 because validation macro-F1 peaked at the last epoch in 5 of 6 runs. "
        "The earlier 6-epoch run (category 0.9432 +/- 0.0257, urgency 0.8527 +/- 0.0069) "
        "is not stored."
    ),
    "early_stopping_patience": 2,
    "bf16": True,
    "use_kernels": False,
    "val_size": 0.15,
    "split_seed": 42,
    "seeds": [42, 43, 44],
    "loss": "cross-entropy with balanced class weights from the training split",
    "input": "raw text (no normalize_arabic)",
}


class WeightedTrainer(Trainer):
    # The loss is a per-batch mean, so Trainer must still divide it for gradient accumulation.
    loss_is_scaled_for_ga = False

    def __init__(self, *args, class_weights: torch.Tensor, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs["labels"]
        outputs = model(**{k: v for k, v in inputs.items() if k != "labels"})
        loss = F.cross_entropy(
            outputs.logits.float(), labels, weight=self.class_weights.to(labels.device)
        )
        return (loss, outputs) if return_outputs else loss


def encode(tokenizer, texts: list[str], label_ids: list[int] | None = None) -> list[dict]:
    enc = tokenizer(texts, truncation=True, max_length=HPARAMS["max_length"])
    rows = [{key: enc[key][i] for key in enc} for i in range(len(texts))]
    if label_ids is not None:
        for row, label_id in zip(rows, label_ids, strict=True):
            row["labels"] = label_id
    return rows


def compute_metrics(eval_pred) -> dict[str, float]:
    preds = eval_pred.predictions.argmax(axis=-1)
    return {"macro_f1": f1_score(eval_pred.label_ids, preds, average="macro", zero_division=0)}


def train_one(
    target: str,
    labels: tuple[str, ...],
    seed: int,
    split: tuple[list[dict], list[dict]],
    test_texts: list[str],
    tokenizer,
    revision: str,
) -> tuple[Trainer, dict, list[str]]:
    """Train one seed; return the trainer (best epoch loaded), its summary and test predictions."""
    label2id, id2label = label_maps(labels)
    train_rows, val_rows = split
    y_train = [r[target] for r in train_rows]
    weights = balanced_class_weights(y_train, labels)

    set_seed(seed)
    # transformers 5 enables Hub kernels by default; they re-query the Hub on every
    # train/eval switch (rate-limited) and swap in downloaded code, so keep them off.
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        revision=revision,
        num_labels=len(labels),
        id2label=id2label,
        label2id=label2id,
        use_kernels=HPARAMS["use_kernels"],
    )
    args = TrainingArguments(
        output_dir=str(RUNS_DIR / f"{target}_seed{seed}"),
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="epoch",
        save_only_model=True,
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        per_device_train_batch_size=HPARAMS["batch_size"],
        per_device_eval_batch_size=HPARAMS["eval_batch_size"],
        learning_rate=HPARAMS["learning_rate"],
        weight_decay=HPARAMS["weight_decay"],
        # transformers v5: a float below 1 is a ratio of total steps (warmup_ratio was removed).
        warmup_steps=HPARAMS["warmup_ratio"],
        num_train_epochs=HPARAMS["max_epochs"],
        bf16=HPARAMS["bf16"],
        dataloader_num_workers=0,
        seed=seed,
        report_to="none",
        disable_tqdm=True,
    )
    trainer = WeightedTrainer(
        model=model,
        args=args,
        data_collator=DataCollatorWithPadding(tokenizer),
        train_dataset=encode(tokenizer, [r["text"] for r in train_rows], [label2id[y] for y in y_train]),
        eval_dataset=encode(
            tokenizer, [r["text"] for r in val_rows], [label2id[r[target]] for r in val_rows]
        ),
        processing_class=tokenizer,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=HPARAMS["early_stopping_patience"])],
        class_weights=torch.tensor(weights),
    )
    trainer.train()

    evals = [e for e in trainer.state.log_history if "eval_macro_f1" in e]
    best_val = trainer.state.best_metric
    best_epoch = next(int(e["epoch"]) for e in evals if e["eval_macro_f1"] == best_val)

    # The only place the test set is scored for this seed; it has no labels in the trainer.
    logits = trainer.predict(encode(tokenizer, test_texts)).predictions
    test_pred = [id2label[i] for i in logits.argmax(axis=-1).tolist()]

    summary = {
        "seed": seed,
        "val_macro_f1": float(best_val),
        "best_epoch": best_epoch,
        "epochs_run": len(evals),
        "val_macro_f1_by_epoch": [float(e["eval_macro_f1"]) for e in evals],
    }
    return trainer, summary, test_pred


def evaluate_target(
    target: str, labels: tuple[str, ...], train: list[dict], test: list[dict], tokenizer, revision
) -> dict:
    split = stratified_split(train, target, HPARAMS["val_size"], HPARAMS["split_seed"])
    test_texts = [r["text"] for r in test]
    y_test = [r[target] for r in test]
    out_dir = MODELS_DIR / f"arabert_{target}"

    runs: list[dict] = []
    best: tuple[float, int, list[str]] | None = None
    for seed in HPARAMS["seeds"]:
        trainer, summary, y_pred = train_one(
            target, labels, seed, split, test_texts, tokenizer, revision
        )
        summary["test_macro_f1"] = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
        summary["test_accuracy"] = float(accuracy_score(y_test, y_pred))
        runs.append(summary)
        print(f"{target} seed {seed}: {summary}", flush=True)

        # Selection uses validation macro-F1 only; ties keep the earlier seed.
        if best is None or summary["val_macro_f1"] > best[0]:
            best = (summary["val_macro_f1"], seed, y_pred)
            shutil.rmtree(out_dir, ignore_errors=True)
            trainer.save_model(str(out_dir))
        shutil.rmtree(trainer.args.output_dir, ignore_errors=True)
        del trainer
        torch.cuda.empty_cache()

    _, best_seed, y_pred = best
    test_f1 = [r["test_macro_f1"] for r in runs]
    return {
        "train_rows": len(split[0]),
        "val_rows": len(split[1]),
        "class_weights": dict(
            zip(labels, balanced_class_weights([r[target] for r in split[0]], labels), strict=True)
        ),
        "runs": runs,
        "test_macro_f1_mean": statistics.mean(test_f1),
        "test_macro_f1_std": statistics.stdev(test_f1),
        "selected_seed": best_seed,
        "selected": {
            "classification_report": classification_report(
                y_test, y_pred, labels=list(labels), output_dict=True, zero_division=0
            ),
            "confusion_matrix": {
                "labels": list(labels),
                "matrix": confusion_matrix(y_test, y_pred, labels=list(labels)).tolist(),
            },
            "style_macro_f1": macro_f1_by_group(y_test, y_pred, [r["style"] for r in test]),
            "hard_subset": macro_f1_subset(y_test, y_pred, [r["hard"] == "1" for r in test]),
        },
    }


def main() -> None:
    try:
        test, test_sha = read_verified_csv(TEST_CSV, TEST_SHA)
    except ValueError as e:
        raise SystemExit(str(e)) from None
    with TRAIN_CSV.open(encoding="utf-8", newline="") as f:
        train = list(csv.DictReader(f))
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available; run with: uv run --group train ...")

    revision = HfApi().model_info(MODEL_NAME).sha
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, revision=revision)
    lengths = [len(ids) for ids in tokenizer([r["text"] for r in train])["input_ids"]]
    n_truncated = sum(n > HPARAMS["max_length"] for n in lengths)

    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    targets = {
        t: evaluate_target(t, labels, train, test, tokenizer, revision)
        for t, labels in TARGETS.items()
    }
    total_seconds = time.perf_counter() - start
    shutil.rmtree(RUNS_DIR, ignore_errors=True)

    result = {
        "model": MODEL_NAME,
        "model_revision": revision,
        "hyperparameters": HPARAMS,
        "std": "sample standard deviation (ddof=1) over seeds",
        "train_rows": len(train),
        "test_rows": len(test),
        "truncation": {
            "max_length": HPARAMS["max_length"],
            "train_texts_truncated": n_truncated,
            "train_texts_truncated_pct": 100 * n_truncated / len(train),
            "max_train_tokens": max(lengths),
        },
        "test_sha256": test_sha,
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "peak_gpu_memory_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "peak_gpu_memory_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
        "total_training_seconds": total_seconds,
        "targets": targets,
    }
    OUT_JSON.parent.mkdir(exist_ok=True)
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    for target, r in targets.items():
        print(
            f"{target:<9} test macro-F1 {r['test_macro_f1_mean']:.4f} +/- "
            f"{r['test_macro_f1_std']:.4f}  selected seed {r['selected_seed']}"
        )
    print(f"wrote {OUT_JSON.relative_to(ROOT)}")


if __name__ == "__main__":
    # The Windows console defaults to cp1252, which cannot encode Arabic.
    sys.stdout.reconfigure(encoding="utf-8")
    main()

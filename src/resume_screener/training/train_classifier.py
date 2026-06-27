"""Fine-tune the transformer resume classifier (resume-safe, anti-overfitting).

Key choices (see docs/model_selection.md for the rationale):
  * **Class-weighted cross-entropy + label smoothing** — handles the long-tailed
    24-class distribution and over-confidence on ~2.5k rows.
  * **Layer freezing** (embeddings + bottom N layers) — strong regulariser.
  * **Early stopping on macro-F1** with ``load_best_model_at_end`` — never ship an
    over-trained epoch.
  * **bf16 + TF32** on H100; resume-from-checkpoint for Colab disconnects.
  * **transformers-version-robust** ``TrainingArguments`` construction (handles
    ``eval_strategy`` vs the removed ``evaluation_strategy``).

Saves the best model to ``<output_dir>/latest`` with ``label_map.json`` and
``model_metadata.json`` (versioning).
"""

from __future__ import annotations

import inspect
import shutil
from pathlib import Path
from typing import Dict, List, Optional

from ..config import AppConfig
from ..data.dataset import ClassificationData, compute_class_weights, load_classification_dataset
from ..logging_utils import get_logger
from ..models.classifier import build_model_and_tokenizer
from ..models.model_registry import save_model_metadata, write_label_map

logger = get_logger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Metrics
# ─────────────────────────────────────────────────────────────────────────────

def compute_metrics(eval_pred):
    import numpy as np
    from sklearn.metrics import accuracy_score, f1_score

    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "macro_f1": f1_score(labels, preds, average="macro", zero_division=0),
        "weighted_f1": f1_score(labels, preds, average="weighted", zero_division=0),
        "micro_f1": f1_score(labels, preds, average="micro", zero_division=0),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Weighted Trainer
# ─────────────────────────────────────────────────────────────────────────────

def _make_weighted_trainer_cls(class_weights, label_smoothing: float):
    import torch
    from torch import nn
    from transformers import Trainer

    class WeightedTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            logits = outputs.logits
            weight = None
            if class_weights is not None:
                weight = torch.as_tensor(class_weights, dtype=logits.dtype, device=logits.device)
            loss_fct = nn.CrossEntropyLoss(weight=weight, label_smoothing=label_smoothing)
            loss = loss_fct(logits.view(-1, logits.size(-1)), labels.view(-1))
            return (loss, outputs) if return_outputs else loss

    return WeightedTrainer


# ─────────────────────────────────────────────────────────────────────────────
# Version-robust TrainingArguments
# ─────────────────────────────────────────────────────────────────────────────

def _build_training_args(cfg, output_dir: Path, bf16: bool, fp16: bool):
    from transformers import TrainingArguments

    sig = set(inspect.signature(TrainingArguments.__init__).parameters)
    eval_key = "eval_strategy" if "eval_strategy" in sig else "evaluation_strategy"
    kwargs = dict(
        output_dir=str(output_dir),
        num_train_epochs=cfg.num_train_epochs,
        learning_rate=cfg.learning_rate,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        per_device_eval_batch_size=cfg.per_device_eval_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        weight_decay=cfg.weight_decay,
        warmup_ratio=cfg.warmup_ratio,
        lr_scheduler_type=cfg.lr_scheduler_type,
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model=cfg.metric_for_best_model,
        greater_is_better=cfg.greater_is_better,
        logging_steps=20,
        report_to="none",
        seed=cfg.seed,
        bf16=bf16,
        fp16=fp16,
        gradient_checkpointing=cfg.gradient_checkpointing,
        dataloader_num_workers=cfg.dataloader_num_workers,
    )
    kwargs[eval_key] = "epoch"
    if "data_seed" in sig:
        kwargs["data_seed"] = cfg.seed
    # filter to keys supported by the installed transformers version
    kwargs = {k: v for k, v in kwargs.items() if k in sig}
    return TrainingArguments(**kwargs)


# ─────────────────────────────────────────────────────────────────────────────
# Train
# ─────────────────────────────────────────────────────────────────────────────

def _setup_precision(cfg) -> Dict[str, bool]:
    import torch

    bf16 = fp16 = False
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        if cfg.bf16 and torch.cuda.is_bf16_supported():
            bf16 = True
        elif cfg.fp16:
            fp16 = True
    return {"bf16": bf16, "fp16": fp16}


def train_classifier(cfg: AppConfig, data: Optional[ClassificationData] = None,
                     limit: Optional[int] = None) -> Dict:
    """Fine-tune + save the classifier; returns the validation+test metrics."""
    from transformers import DataCollatorWithPadding, EarlyStoppingCallback
    from transformers.trainer_utils import get_last_checkpoint   # not exported at the top level

    ccfg = cfg.classifier
    output_dir = Path(ccfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if data is None:
        data = load_classification_dataset(cfg.data, limit=limit)

    model, tokenizer = build_model_and_tokenizer(ccfg, data.num_labels, data.id2label, data.label2id)

    def _tok(batch):
        return tokenizer(batch["text"], truncation=True, max_length=ccfg.max_length)

    train_ds = data.train.map(_tok, batched=True, remove_columns=["text"])
    val_ds = data.val.map(_tok, batched=True, remove_columns=["text"])
    test_ds = data.test.map(_tok, batched=True, remove_columns=["text"])

    class_weights = None
    if ccfg.use_class_weights:
        class_weights = compute_class_weights(list(data.train["label"]), data.num_labels)

    prec = _setup_precision(ccfg)
    args = _build_training_args(ccfg, output_dir, **prec)
    collator = DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8)
    TrainerCls = _make_weighted_trainer_cls(class_weights, ccfg.label_smoothing_factor)

    trainer = TrainerCls(
        model=model, args=args,
        train_dataset=train_ds, eval_dataset=val_ds,
        data_collator=collator, compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=ccfg.early_stopping_patience,
                                         early_stopping_threshold=ccfg.early_stopping_threshold)],
    )
    try:  # newer transformers prefers processing_class over tokenizer
        trainer.processing_class = tokenizer
    except Exception:
        pass

    last_ckpt = None
    if any(output_dir.glob("checkpoint-*")):
        last_ckpt = get_last_checkpoint(str(output_dir))
        if last_ckpt:
            logger.info("Resuming from checkpoint: %s", last_ckpt)

    logger.info("Starting training: %s | %d labels | bf16=%s", ccfg.model_name, data.num_labels, prec["bf16"])
    trainer.train(resume_from_checkpoint=last_ckpt)

    val_metrics = trainer.evaluate(val_ds)
    test_metrics = trainer.evaluate(test_ds, metric_key_prefix="test")
    logger.info("Validation macro-F1=%.4f | Test macro-F1=%.4f",
                val_metrics.get("eval_macro_f1", 0), test_metrics.get("test_macro_f1", 0))

    # Save best model to <output_dir>/latest
    latest = output_dir / "latest"
    if latest.exists():
        shutil.rmtree(latest)
    trainer.save_model(str(latest))
    tokenizer.save_pretrained(str(latest))
    write_label_map(latest, data.label2id, data.id2label)
    save_model_metadata(
        latest, base_model=ccfg.model_name, task="resume-classification",
        config_subset={k: getattr(ccfg, k) for k in (
            "model_name", "max_length", "num_train_epochs", "learning_rate",
            "per_device_train_batch_size", "weight_decay", "label_smoothing_factor",
            "freeze_bottom_layers", "use_class_weights")},
        dataset_info={"dataset": cfg.data.classification_dataset, "num_labels": data.num_labels,
                      "train": len(data.train), "val": len(data.val), "test": len(data.test)},
        metrics={"val": val_metrics, "test": test_metrics},
    )
    logger.info("Saved best model -> %s", latest)
    return {"val": val_metrics, "test": test_metrics, "model_dir": str(latest)}


# ─────────────────────────────────────────────────────────────────────────────
# Baseline training (TF-IDF) — the mandatory comparison floor
# ─────────────────────────────────────────────────────────────────────────────

def train_baseline(cfg: AppConfig, data: Optional[ClassificationData] = None) -> Dict:
    from sklearn.metrics import f1_score
    from ..config import model_dir
    from ..models.baseline_tfidf import TfidfBaseline

    if data is None:
        data = load_classification_dataset(cfg.data)
    train_texts = list(data.train["text"]) if "text" in data.train.column_names else None
    if train_texts is None:  # text was removed during tokenisation upstream; reload
        data = load_classification_dataset(cfg.data)
        train_texts = list(data.train["text"])
    y_train = [data.id2label[i] for i in data.train["label"]]
    y_test = [data.id2label[i] for i in data.test["label"]]

    baseline = TfidfBaseline(seed=cfg.data.seed).fit(train_texts, y_train)
    preds = baseline.predict(list(data.test["text"]))
    macro = f1_score(y_test, preds, average="macro", zero_division=0)
    out_path = Path(model_dir()) / "baselines" / "tfidf_logreg.joblib"
    baseline.save(out_path)
    logger.info("TF-IDF baseline test macro-F1=%.4f -> %s", macro, out_path)
    return {"test_macro_f1": float(macro), "model_path": str(out_path)}


__all__ = ["train_classifier", "train_baseline", "compute_metrics"]

"""Evaluation: baseline vs fine-tuned transformer, with error analysis artifacts.

Produces a single JSON snapshot under ``runs/eval-<timestamp>/`` containing the
headline metrics for every available model, per-class reports and a confusion
matrix — the evidence behind the *baseline comparison* and *error analysis*
requirements. Consumed by the autoreport (charts + report + slides).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

from ..config import AppConfig, run_dir
from ..data.dataset import ClassificationData, load_classification_dataset
from ..logging_utils import get_logger, utc_stamp

logger = get_logger(__name__)


def _metrics(y_true: List[str], y_pred: List[str], labels: List[str]) -> Dict:
    from sklearn.metrics import (accuracy_score, classification_report,
                                 confusion_matrix, f1_score)

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "micro_f1": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
        "per_class": classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "labels": labels,
    }


def _eval_baseline(cfg: AppConfig, data: ClassificationData, split_texts, y_true) -> Optional[Dict]:
    from ..config import model_dir
    from ..models.baseline_tfidf import TfidfBaseline

    path = Path(model_dir()) / "baselines" / "tfidf_logreg.joblib"
    if not path.exists():
        from .train_classifier import train_baseline
        logger.info("No baseline found; training it now.")
        train_baseline(cfg, data)
    baseline = TfidfBaseline.load(path)
    preds = baseline.predict(split_texts)
    return _metrics(y_true, list(preds), data.labels)


def _eval_transformer(cfg: AppConfig, data: ClassificationData, split_texts, y_true) -> Optional[Dict]:
    try:
        from ..models.classifier import ResumeClassifier
        clf = ResumeClassifier.from_config(cfg.classifier)
    except Exception as exc:
        logger.info("Transformer not available for eval (%s).", exc)
        return None
    preds = [p.category for p in clf.predict(split_texts, batch_size=cfg.classifier.per_device_eval_batch_size)]
    return _metrics(y_true, preds, data.labels)


def evaluate(cfg: AppConfig, split: str = "test", data: Optional[ClassificationData] = None) -> Dict:
    if data is None:
        data = load_classification_dataset(cfg.data)
    ds = {"train": data.train, "val": data.val, "test": data.test}[split]
    texts = list(ds["text"])
    y_true = [data.id2label[i] for i in ds["label"]]

    results = {
        "split": split,
        "dataset": cfg.data.classification_dataset,
        "n_examples": len(texts),
        "models": {},
    }
    base = _eval_baseline(cfg, data, texts, y_true)
    if base:
        results["models"]["tfidf_baseline"] = base
    trans = _eval_transformer(cfg, data, texts, y_true)
    if trans:
        results["models"]["transformer"] = trans

    # comparison summary
    summary = {name: {"macro_f1": m["macro_f1"], "accuracy": m["accuracy"]}
               for name, m in results["models"].items()}
    results["summary"] = summary
    if "transformer" in summary and "tfidf_baseline" in summary:
        lift = summary["transformer"]["macro_f1"] - summary["tfidf_baseline"]["macro_f1"]
        results["transformer_lift_macro_f1"] = round(lift, 4)

    out_dir = run_dir() / f"eval-{utc_stamp()}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "eval.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    logger.info("Eval written -> %s | %s", out_dir / "eval.json", summary)
    return results


__all__ = ["evaluate"]

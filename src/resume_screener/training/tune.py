"""Hyperparameter tuning.

Two tiers (the assignment asks for *at least basic* tuning):
  * **Baseline** — ``RandomizedSearchCV`` over the TF-IDF + LogisticRegression
    pipeline (fast, CPU, always runs).
  * **Transformer** — an optional small Optuna sweep over learning-rate / weight-
    decay / freeze-depth, scored by validation macro-F1 (skipped gracefully if
    Optuna is absent). The best params are written to a JSON the trainer can read.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional

from ..config import AppConfig, run_dir
from ..data.dataset import load_classification_dataset
from ..logging_utils import get_logger, utc_stamp

logger = get_logger(__name__)


def tune_baseline(cfg: AppConfig, n_iter: int = 20) -> Dict:
    import numpy as np
    from sklearn.model_selection import RandomizedSearchCV
    from ..models.baseline_tfidf import TfidfBaseline

    data = load_classification_dataset(cfg.data)
    X = list(data.train["text"]) + list(data.val["text"])
    y = [data.id2label[i] for i in data.train["label"]] + [data.id2label[i] for i in data.val["label"]]

    pipe = TfidfBaseline(seed=cfg.data.seed).build()
    param_dist = {
        "clf__C": np.logspace(-1, 2, 20),
        "features__word__min_df": [1, 2, 3, 5],
        "features__word__ngram_range": [(1, 1), (1, 2)],
        "features__char__ngram_range": [(2, 4), (3, 5)],
    }
    search = RandomizedSearchCV(
        pipe, param_dist, n_iter=n_iter, scoring="f1_macro",
        cv=3, random_state=cfg.data.seed, n_jobs=-1, verbose=1,
    )
    logger.info("Tuning TF-IDF baseline (%d iters)...", n_iter)
    search.fit(X, y)
    result = {"best_score_macro_f1": float(search.best_score_),
              "best_params": {k: str(v) for k, v in search.best_params_.items()}}
    out = run_dir() / f"tune-baseline-{utc_stamp()}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    logger.info("Best baseline macro-F1=%.4f -> %s", search.best_score_, out)
    return result


def tune_transformer(cfg: AppConfig, n_trials: int = 6, limit: Optional[int] = 1200) -> Dict:
    """Small Optuna sweep over LR / weight-decay / freeze-depth (optional)."""
    try:
        import optuna  # type: ignore
    except Exception:
        logger.warning("Optuna not installed; skipping transformer tuning.")
        return {"skipped": True}

    import copy
    from .train_classifier import train_classifier

    data = load_classification_dataset(cfg.data, limit=limit)

    def objective(trial):
        trial_cfg = copy.deepcopy(cfg)
        trial_cfg.classifier.learning_rate = trial.suggest_float("learning_rate", 1e-5, 6e-5, log=True)
        trial_cfg.classifier.weight_decay = trial.suggest_float("weight_decay", 0.0, 0.2)
        trial_cfg.classifier.freeze_bottom_layers = trial.suggest_categorical("freeze_bottom_layers", [0, 4, 6, 8])
        trial_cfg.classifier.num_train_epochs = 3
        trial_cfg.classifier.output_subdir = f"classifier_tune/trial_{trial.number}"
        res = train_classifier(trial_cfg, data=data)
        return res["val"].get("eval_macro_f1", 0.0)

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials)
    result = {"best_value_macro_f1": study.best_value, "best_params": study.best_params}
    out = run_dir() / f"tune-transformer-{utc_stamp()}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    logger.info("Best transformer params: %s (macro-F1=%.4f)", study.best_params, study.best_value)
    return result


__all__ = ["tune_baseline", "tune_transformer"]

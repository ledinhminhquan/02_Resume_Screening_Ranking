"""Error analysis for the resume classifier (privacy-preserving).

This module turns the raw evaluation snapshot into *actionable* error diagnostics
— the kind a reviewer needs to decide where the model is weak and which classes
to invest in next. It answers three questions:

1. **What does the model confuse?**  The top-N most-confused ``(true, pred)``
   label pairs, read straight off the confusion matrix.
2. **Which classes are weakest?**  Per-class precision / recall / F1, sorted
   worst-first, plus the headline macro / micro / weighted F1.
3. **Where do errors concentrate by document length?**  A length-stratified
   accuracy breakdown (short / medium / long resumes), since transformer and
   TF-IDF models degrade very differently as inputs grow.

Privacy
-------
This is an *analysis artifact*: it is committed/inspected and must never leak
candidate data. We therefore write **only aggregate statistics** — counts,
label strings, lengths and metrics. No raw resume text (not even snippets,
not even of misclassified examples) ever touches the output JSON.

Robustness
----------
Heavy / optional dependencies (``torch``/``transformers`` via
:class:`ResumeClassifier`, ``datasets`` via :func:`load_classification_dataset`)
are imported lazily and wrapped in try/except. If the fine-tuned transformer is
unavailable we fall back to the TF-IDF baseline; if the dataset cannot be
reloaded we still return the confusion-matrix-derived analysis and flag the
length breakdown as skipped — a missing optional dep degrades the report, it
never crashes the autopilot.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from ..config import AppConfig, model_dir, run_dir
from ..logging_utils import get_logger, utc_now_iso, utc_stamp
from ..training.evaluate import evaluate

logger = get_logger(__name__)

# Length buckets (in characters). Chosen to mirror typical resume sizes:
#   * short  : one-pager / stub résumés that may lack signal
#   * medium : the bulk of well-formed résumés
#   * long   : multi-page CVs that exceed most transformer context windows
_SHORT_MAX = 512
_LONG_MIN = 2000


# ─────────────────────────────────────────────────────────────────────────────
# Confusion-matrix diagnostics
# ─────────────────────────────────────────────────────────────────────────────

def _top_confused_pairs(
    confusion_matrix: List[List[int]],
    labels: List[str],
    top_n: int = 10,
) -> List[Dict]:
    """Return the ``top_n`` most-confused off-diagonal ``(true, pred)`` cells.

    Each entry is ``{true, pred, count}``. Diagonal cells (correct predictions)
    are skipped, and only non-zero confusions are reported. Ties are broken by
    the (true, pred) label order so the output is deterministic.
    """
    pairs: List[Dict] = []
    for i, true_label in enumerate(labels):
        row = confusion_matrix[i] if i < len(confusion_matrix) else []
        for j, pred_label in enumerate(labels):
            if i == j:  # correct prediction — not a confusion
                continue
            count = int(row[j]) if j < len(row) else 0
            if count > 0:
                pairs.append({"true": true_label, "pred": pred_label, "count": count})
    # Sort by count desc, then by label names for stable ordering.
    pairs.sort(key=lambda p: (-p["count"], p["true"], p["pred"]))
    return pairs[:top_n]


def _per_class_sorted(per_class: Dict, labels: List[str]) -> List[Dict]:
    """Flatten sklearn's ``classification_report`` dict into a worst-first list.

    ``per_class`` is the ``output_dict=True`` report: a mapping of label →
    ``{precision, recall, f1-score, support}`` plus aggregate rows
    ("accuracy", "macro avg", "weighted avg") which we exclude. The result is
    sorted ascending by F1 (then recall) so the weakest classes surface first.
    """
    aggregate_keys = {"accuracy", "macro avg", "micro avg", "weighted avg", "samples avg"}
    rows: List[Dict] = []
    for label in labels:
        stats = per_class.get(label)
        if not isinstance(stats, dict):
            continue
        rows.append(
            {
                "label": label,
                "precision": round(float(stats.get("precision", 0.0)), 4),
                "recall": round(float(stats.get("recall", 0.0)), 4),
                "f1": round(float(stats.get("f1-score", 0.0)), 4),
                "support": int(stats.get("support", 0)),
            }
        )
    # Defensive: include any per-class keys not covered by `labels` (shouldn't
    # normally happen) but never the aggregate rows.
    for key, stats in per_class.items():
        if key in aggregate_keys or key in labels or not isinstance(stats, dict):
            continue
        rows.append(
            {
                "label": str(key),
                "precision": round(float(stats.get("precision", 0.0)), 4),
                "recall": round(float(stats.get("recall", 0.0)), 4),
                "f1": round(float(stats.get("f1-score", 0.0)), 4),
                "support": int(stats.get("support", 0)),
            }
        )
    rows.sort(key=lambda r: (r["f1"], r["recall"], r["label"]))
    return rows


def _pick_model(models: Dict[str, Dict]) -> Tuple[Optional[str], Optional[Dict]]:
    """Choose the model to analyse: transformer if present, else baseline."""
    if "transformer" in models:
        return "transformer", models["transformer"]
    if "tfidf_baseline" in models:
        return "tfidf_baseline", models["tfidf_baseline"]
    # Fall back to whatever single model the evaluator produced.
    for name, metrics in models.items():
        return name, metrics
    return None, None


# ─────────────────────────────────────────────────────────────────────────────
# Length-stratified error breakdown
# ─────────────────────────────────────────────────────────────────────────────

def _bucket_for_length(n_chars: int) -> str:
    """Map a character count to a length bucket name."""
    if n_chars < _SHORT_MAX:
        return "short"
    if n_chars > _LONG_MIN:
        return "long"
    return "medium"


def _predict_for_split(cfg: AppConfig, texts: List[str]) -> Tuple[Optional[List[str]], str]:
    """Predict categories for ``texts`` using the best available model.

    Tries the fine-tuned transformer first (matching the analysed model), and
    degrades to the TF-IDF baseline if transformers/torch or the trained model
    are unavailable. Returns ``(predictions, model_used)``; ``predictions`` is
    ``None`` if no predictor could be loaded.
    """
    # 1) Preferred: the fine-tuned transformer classifier.
    try:
        from ..models.classifier import ResumeClassifier

        clf = ResumeClassifier.from_config(cfg.classifier)
        preds = [
            p.category
            for p in clf.predict(
                texts, batch_size=cfg.classifier.per_device_eval_batch_size
            )
        ]
        return preds, "transformer"
    except Exception as exc:  # missing weights / torch / transformers
        logger.info("Transformer unavailable for length breakdown (%s); trying baseline.", exc)

    # 2) Fallback: the TF-IDF + LogisticRegression baseline.
    try:
        from ..models.baseline_tfidf import TfidfBaseline

        path = Path(model_dir()) / "baselines" / "tfidf_logreg.joblib"
        if not path.exists():
            logger.info("No baseline model at %s; length breakdown skipped.", path)
            return None, "none"
        baseline = TfidfBaseline.load(path)
        return list(baseline.predict(texts)), "tfidf_baseline"
    except Exception as exc:
        logger.warning("Baseline unavailable for length breakdown (%s); skipping.", exc)
        return None, "none"


def _length_stratified_breakdown(cfg: AppConfig, split: str) -> Dict:
    """Compute per-length-bucket accuracy on the chosen split.

    Reloads the classification split, predicts labels with the best available
    model, buckets every example by raw character length and reports per-bucket
    accuracy + counts. Returns a dict that always carries a ``status`` so callers
    can tell whether the breakdown ran. **Only lengths / labels / counts are
    surfaced — never the text itself.**
    """
    result: Dict = {
        "status": "ok",
        "model_used": "none",
        "buckets": {
            "short": {"definition": f"len < {_SHORT_MAX} chars"},
            "medium": {"definition": f"{_SHORT_MAX} <= len <= {_LONG_MIN} chars"},
            "long": {"definition": f"len > {_LONG_MIN} chars"},
        },
        "length_summary": {},
    }

    # Reload the split (lazily imports `datasets`).
    try:
        from ..data.dataset import load_classification_dataset

        data = load_classification_dataset(cfg.data)
        ds = {"train": data.train, "val": data.val, "test": data.test}[split]
        texts = list(ds["text"])
        y_true = [data.id2label[i] for i in ds["label"]]
    except Exception as exc:
        logger.warning("Could not reload classification split for length breakdown (%s).", exc)
        result["status"] = "skipped"
        result["reason"] = f"dataset_unavailable: {exc}"
        return result

    if not texts:
        result["status"] = "skipped"
        result["reason"] = "empty_split"
        return result

    # Predict with the best available model.
    y_pred, model_used = _predict_for_split(cfg, texts)
    result["model_used"] = model_used
    if y_pred is None or len(y_pred) != len(y_true):
        result["status"] = "skipped"
        result["reason"] = "no_predictor_available" if y_pred is None else "prediction_count_mismatch"
        return result

    # Tally correct/total per bucket, plus a length distribution summary.
    tally: Dict[str, Dict[str, int]] = {
        "short": {"correct": 0, "total": 0},
        "medium": {"correct": 0, "total": 0},
        "long": {"correct": 0, "total": 0},
    }
    lengths: List[int] = []
    for text, true_label, pred_label in zip(texts, y_true, y_pred):
        n_chars = len(text)
        lengths.append(n_chars)
        bucket = _bucket_for_length(n_chars)
        tally[bucket]["total"] += 1
        if true_label == pred_label:
            tally[bucket]["correct"] += 1

    for bucket, counts in tally.items():
        total = counts["total"]
        acc = (counts["correct"] / total) if total else None
        result["buckets"][bucket].update(
            {
                "n_examples": total,
                "correct": counts["correct"],
                "accuracy": round(acc, 4) if acc is not None else None,
            }
        )

    # Aggregate length stats (no text — just the distribution).
    lengths_sorted = sorted(lengths)
    n = len(lengths_sorted)
    result["length_summary"] = {
        "n_examples": n,
        "min_chars": lengths_sorted[0],
        "max_chars": lengths_sorted[-1],
        "mean_chars": round(sum(lengths_sorted) / n, 1),
        "median_chars": lengths_sorted[n // 2],
    }
    return result


# ─────────────────────────────────────────────────────────────────────────────
# Public entrypoint
# ─────────────────────────────────────────────────────────────────────────────

def error_analysis(cfg: AppConfig, split: str = "test") -> dict:
    """Run a privacy-preserving error analysis on the classifier.

    Pipeline
    --------
    1. Call :func:`evaluate` to obtain per-model metrics + confusion matrices.
    2. Pick the transformer (preferred) or baseline model and derive:
       top-10 confused ``(true, pred)`` pairs, per-class P/R/F1 sorted
       worst-first, and the overall macro / micro / weighted F1.
    3. Compute a length-stratified accuracy breakdown by re-predicting the same
       split (short / medium / long buckets).
    4. Write ``runs/error_analysis/error-analysis-<stamp>.json`` and return the
       same dict.

    The output contains only aggregate statistics — never raw resume text.

    Parameters
    ----------
    cfg : AppConfig
        Loaded application config.
    split : str
        Which split to analyse (``"train"`` / ``"val"`` / ``"test"``).

    Returns
    -------
    dict
        The full analysis report (also persisted to disk).
    """
    stamp = utc_stamp()
    report: Dict = {
        "kind": "error_analysis",
        "generated_at": utc_now_iso(),
        "split": split,
        "dataset": cfg.data.classification_dataset,
        "analyzed_model": None,
        "n_examples": None,
        "overall_f1": {},
        "top_confused_pairs": [],
        "per_class_worst_first": [],
        "length_stratified": {},
        "warnings": [],
    }

    # ---- 1. Evaluate (degrade gracefully if it fails entirely) -------------
    try:
        eval_results = evaluate(cfg, split)
    except Exception as exc:
        logger.warning("evaluate() failed during error analysis (%s).", exc)
        report["warnings"].append(f"evaluate_failed: {exc}")
        return _write_report(report, stamp)

    report["n_examples"] = eval_results.get("n_examples")
    models = eval_results.get("models", {})
    if not models:
        report["warnings"].append("no_models_evaluated")
        # Still attempt the (independent) length breakdown below.
    else:
        model_name, metrics = _pick_model(models)
        report["analyzed_model"] = model_name
        if metrics:
            labels = metrics.get("labels", [])
            cm = metrics.get("confusion_matrix", [])
            per_class = metrics.get("per_class", {})

            report["overall_f1"] = {
                "macro_f1": round(float(metrics.get("macro_f1", 0.0)), 4),
                "micro_f1": round(float(metrics.get("micro_f1", 0.0)), 4),
                "weighted_f1": round(float(metrics.get("weighted_f1", 0.0)), 4),
                "accuracy": round(float(metrics.get("accuracy", 0.0)), 4),
            }
            report["top_confused_pairs"] = _top_confused_pairs(cm, labels, top_n=10)
            report["per_class_worst_first"] = _per_class_sorted(per_class, labels)

    # ---- 2. Length-stratified breakdown (independent best-effort) ----------
    try:
        report["length_stratified"] = _length_stratified_breakdown(cfg, split)
    except Exception as exc:
        logger.warning("Length-stratified breakdown failed (%s).", exc)
        report["length_stratified"] = {"status": "skipped", "reason": str(exc)}
        report["warnings"].append(f"length_breakdown_failed: {exc}")

    return _write_report(report, stamp)


def _write_report(report: Dict, stamp: str) -> Dict:
    """Persist the report under ``runs/error_analysis/`` and return it."""
    out_dir = run_dir() / "error_analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"error-analysis-{stamp}.json"
    try:
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        report["output_path"] = str(out_path)
        logger.info("Error analysis written -> %s", out_path)
    except Exception as exc:
        logger.warning("Failed to write error analysis JSON (%s).", exc)
        report["warnings"].append(f"write_failed: {exc}")
    return report


__all__ = ["error_analysis"]

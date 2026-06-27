"""One-button autopilot orchestration.

This module wires every stage of the project into a *single, resilient* pipeline:

    tune (optional) -> train -> evaluate -> latency benchmark
        -> error analysis -> fairness -> PDF report -> PPTX slides
        -> grading checklist -> submission bundle (manifest + zip)

Design principles
-----------------
* **Never crash the run.** Each stage is wrapped in its own ``try/except`` and
  reported through :func:`_step`. A failed (or missing-optional-dependency)
  stage logs a warning, records ``status="error"`` and the pipeline *continues*
  to the next stage. The autopilot always returns a structured summary.
* **Lazy, graceful imports.** The heavy / optional sibling modules
  (``analysis.*``, ``autoreport.*``, ``grading.*``) and their transitive deps
  (torch, matplotlib, reportlab, python-pptx, datasets, ...) are imported
  *inside* the stage functions. If an import fails we degrade to a recorded
  "error" status rather than aborting.
* **Idempotent-friendly.** Re-running is safe: artifacts are written under a
  fresh ``run_dir()/autopilot-<stamp>/`` and a fresh submission directory, and
  training stages are skippable via flags so a second pass can re-use models.
* **Privacy.** Only aggregate statuses / metrics / file paths are written to the
  manifest — never raw resume text.

Public entrypoint: :func:`run_autopilot`.
"""

from __future__ import annotations

import json
import shutil
import time
import zipfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from ..config import (
    AppConfig,
    artifacts_dir,
    ensure_dirs,
    run_dir,
)
from ..logging_utils import get_logger, utc_now_iso, utc_stamp

logger = get_logger(__name__)

__all__ = ["run_autopilot"]


def _transformer_training_feasible() -> tuple:
    """Whether the transformer classifier can actually be (down)loaded + fine-tuned here.

    The TF-IDF baseline always runs (sklearn-only), but the transformer needs torch + transformers
    AND network access to fetch the base model. Offline / no-torch environments skip it gracefully -
    mirroring the offline-first design of the sibling systems - so the autopilot degrades to the
    baseline instead of recording an error.
    """
    import os
    from importlib.util import find_spec

    if find_spec("torch") is None or find_spec("transformers") is None:
        return False, "torch/transformers not installed"
    if (os.environ.get("HF_HUB_OFFLINE", "0") in ("1", "true", "True")
            or os.environ.get("TRANSFORMERS_OFFLINE", "0") in ("1", "true", "True")):
        return False, "offline mode (HF_HUB_OFFLINE) - base model cannot be downloaded"
    return True, ""


# ─────────────────────────────────────────────────────────────────────────────
# Stage runner
# ─────────────────────────────────────────────────────────────────────────────

def _step(
    steps: List[Dict[str, Any]],
    name: str,
    fn: Callable[[], Any],
    *,
    skip: bool = False,
    skip_reason: str = "disabled",
) -> Optional[Any]:
    """Run a single pipeline stage, recording its outcome and never raising.

    Parameters
    ----------
    steps:
        The running list of stage-status records (mutated in place).
    name:
        Human-readable stage identifier (used in logs + the manifest).
    fn:
        Zero-argument callable that performs the stage and returns a JSON-able
        result (or ``None``).
    skip:
        When ``True`` the stage is not executed and is recorded as ``skipped``.
    skip_reason:
        Why the stage was skipped (only used when ``skip`` is True).

    Returns
    -------
    The value returned by ``fn`` on success, otherwise ``None`` (on skip/error).
    The caller can use the return value to feed downstream stages, but must
    tolerate ``None``.
    """
    if skip:
        logger.info("autopilot: skipping step '%s' (%s)", name, skip_reason)
        steps.append({"step": name, "status": "skipped", "reason": skip_reason})
        return None

    logger.info("autopilot: starting step '%s'", name)
    started = time.perf_counter()
    try:
        result = fn()
    except Exception as exc:  # noqa: BLE001 — resilience is the whole point here
        elapsed = round(time.perf_counter() - started, 3)
        # Log full traceback at debug level; a concise warning at info/warning.
        logger.warning("autopilot: step '%s' failed after %ss: %s", name, elapsed, exc)
        logger.debug("autopilot: step '%s' traceback", name, exc_info=True)
        steps.append(
            {
                "step": name,
                "status": "error",
                "elapsed_s": elapsed,
                "error": f"{type(exc).__name__}: {exc}",
            }
        )
        return None

    elapsed = round(time.perf_counter() - started, 3)
    logger.info("autopilot: step '%s' ok (%ss)", name, elapsed)
    steps.append(
        {
            "step": name,
            "status": "ok",
            "elapsed_s": elapsed,
            "summary": _summarize(result),
        }
    )
    return result


def _summarize(result: Any) -> Any:
    """Produce a compact, JSON-safe summary of a stage result for the manifest.

    We deliberately avoid dumping large nested structures (full per-class
    reports, confusion matrices, etc.) into the manifest — only headline
    numbers and small scalars are kept so the manifest stays readable.
    """
    if result is None:
        return None
    if isinstance(result, (str, int, float, bool)):
        return result
    if isinstance(result, Path):
        return str(result)
    if isinstance(result, dict):
        out: Dict[str, Any] = {}
        # Whitelist the headline keys we care about; truncate everything else.
        interesting = (
            "split",
            "n_examples",
            "model_dir",
            "model_path",
            "test_macro_f1",
            "transformer_lift_macro_f1",
            "summary",
            "p50_ms",
            "p95_ms",
            "p99_ms",
            "mean_ms",
            "n",
            "path",
            "report",
            "slides",
            "score",
            "total",
            "passed",
            "warnings",
            "failed",
            "status",
        )
        for key in interesting:
            if key in result:
                out[key] = _shallow(result[key])
        # Surface nested headline metrics from evaluate()'s structure.
        if "val" in result and isinstance(result["val"], dict):
            out["val_macro_f1"] = result["val"].get("eval_macro_f1")
        if "test" in result and isinstance(result["test"], dict):
            out["test_macro_f1"] = result["test"].get("test_macro_f1")
        return out or _shallow(result)
    if isinstance(result, (list, tuple)):
        return f"<{type(result).__name__} len={len(result)}>"
    return str(result)


def _shallow(value: Any) -> Any:
    """Return a JSON-safe, depth-limited view of ``value``."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        # Keep one level; replace nested containers with their type/len marker.
        return {
            k: (v if isinstance(v, (str, int, float, bool, type(None))) else _mark(v))
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return f"<{type(value).__name__} len={len(value)}>"
    return value


def _mark(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _mark(v) for k, v in value.items()} if len(value) <= 6 else f"<dict len={len(value)}>"
    if isinstance(value, (list, tuple)):
        return f"<{type(value).__name__} len={len(value)}>"
    if isinstance(value, Path):
        return str(value)
    return value


# ─────────────────────────────────────────────────────────────────────────────
# Submission bundle helpers
# ─────────────────────────────────────────────────────────────────────────────

def _coerce_path(value: Any) -> Optional[Path]:
    """Best-effort extraction of an output Path from a stage result.

    Report/slides generators may return a ``Path``, a ``str``, or a dict
    containing a ``path``/``report``/``slides`` key. We accept all of them.
    """
    if value is None:
        return None
    if isinstance(value, Path):
        return value
    if isinstance(value, str):
        return Path(value)
    if isinstance(value, dict):
        for key in ("path", "report", "slides", "pdf", "pptx", "output"):
            if key in value and value[key]:
                return _coerce_path(value[key])
    return None


def _copy_into(src: Optional[Path], dst_dir: Path) -> Optional[str]:
    """Copy ``src`` into ``dst_dir`` if it exists; return the destination name."""
    if src is None:
        return None
    try:
        src = Path(src)
        if not src.exists():
            logger.warning("autopilot: artifact not found, cannot bundle: %s", src)
            return None
        dst = dst_dir / src.name
        shutil.copy2(src, dst)
        return dst.name
    except Exception as exc:  # noqa: BLE001
        logger.warning("autopilot: failed to copy %s into submission: %s", src, exc)
        return None


def _zip_dir(src_dir: Path, zip_path: Path) -> bool:
    """Zip the contents of ``src_dir`` into ``zip_path`` (best-effort)."""
    try:
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for path in sorted(src_dir.rglob("*")):
                if path.is_file() and path.resolve() != zip_path.resolve():
                    zf.write(path, arcname=path.relative_to(src_dir))
        return True
    except Exception as exc:  # noqa: BLE001
        logger.warning("autopilot: failed to build submission zip: %s", exc)
        return False


# ─────────────────────────────────────────────────────────────────────────────
# Public entrypoint
# ─────────────────────────────────────────────────────────────────────────────

def run_autopilot(
    cfg: AppConfig,
    title: str = None,
    author: str = None,
    run_tuning: bool = False,
    train: bool = True,
    limit: int = None,
) -> dict:
    """Run the full project pipeline end-to-end and assemble a submission bundle.

    Stages (each isolated; a failure logs + continues):

      1. *(optional)* baseline hyperparameter tuning
      2. *(optional)* train baseline + transformer classifier
      3. evaluate on the test split (baseline vs transformer)
      4. latency benchmark (p50/p95/p99)
      5. privacy-preserving error analysis
      6. fairness slice evaluation
      7. PDF report generation
      8. PPTX slide generation
      9. grading / rubric self-check on the repo root
     10. write ``submission_manifest.json`` (with the grading checklist
         embedded), copy ``report.pdf`` / ``slides.pptx`` into a fresh
         ``artifacts_dir()/submission/submission-<stamp>/`` and zip it.

    Parameters
    ----------
    cfg:
        Fully-resolved application config.
    title, author:
        Branding passed to the report/slide generators. Default to the values
        carried by ``cfg`` when not supplied.
    run_tuning:
        When ``True``, run baseline hyperparameter tuning before training.
    train:
        When ``True`` (default), (re)train the baseline + transformer. Set to
        ``False`` to re-use already-trained models for a fast report-only pass.
    limit:
        Optional cap on the number of training rows (debug / smoke runs).

    Returns
    -------
    dict
        ``{"stamp", "title", "author", "steps": [...], "submission_dir",
        "submission_zip", "manifest_path", "ok"}`` where ``steps`` is the
        per-stage status list and ``ok`` is True iff no stage errored.
    """
    # Resolve branding + ensure the standard artifact tree exists.
    title = title or cfg.project_title
    author = author or cfg.author
    try:
        ensure_dirs()
    except Exception as exc:  # noqa: BLE001
        logger.warning("autopilot: ensure_dirs() failed (continuing): %s", exc)

    stamp = utc_stamp()
    logger.info("autopilot: run %s | title=%r author=%r train=%s tune=%s limit=%s",
                stamp, title, author, train, run_tuning, limit)

    steps: List[Dict[str, Any]] = []

    # Per-run output directory for the autopilot's own JSON summary.
    out_dir = run_dir() / f"autopilot-{stamp}"
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
    except Exception as exc:  # noqa: BLE001
        logger.warning("autopilot: could not create run dir %s: %s", out_dir, exc)

    # ── 1. (optional) baseline tuning ────────────────────────────────────────
    def _tune() -> Any:
        from ..training.tune import tune_baseline
        return tune_baseline(cfg)

    _step(steps, "tune_baseline", _tune, skip=not run_tuning,
          skip_reason="run_tuning=False")

    # ── 2. (optional) training ───────────────────────────────────────────────
    def _train_baseline() -> Any:
        from ..training.train_classifier import train_baseline
        return train_baseline(cfg)

    def _train_transformer() -> Any:
        from ..training.train_classifier import train_classifier
        return train_classifier(cfg, limit=limit)

    _step(steps, "train_baseline", _train_baseline, skip=not train,
          skip_reason="train=False")
    _feasible, _why = _transformer_training_feasible()
    _step(steps, "train_classifier", _train_transformer,
          skip=(not train) or (not _feasible),
          skip_reason="train=False" if not train else _why)

    # ── 3. evaluation (test split) ───────────────────────────────────────────
    def _evaluate() -> Any:
        from ..training.evaluate import evaluate
        return evaluate(cfg, split="test")

    eval_result = _step(steps, "evaluate", _evaluate)

    # ── 4. latency benchmark ─────────────────────────────────────────────────
    def _benchmark() -> Any:
        from ..analysis.latency import benchmark
        return benchmark(cfg, n=60, warmup=5)

    _step(steps, "benchmark", _benchmark)

    # ── 5. error analysis ────────────────────────────────────────────────────
    def _error_analysis() -> Any:
        from ..analysis.error_analysis import error_analysis
        return error_analysis(cfg, split="test")

    _step(steps, "error_analysis", _error_analysis)

    # ── 6. fairness evaluation ───────────────────────────────────────────────
    def _fairness() -> Any:
        from ..analysis.fairness import fairness_eval
        return fairness_eval(cfg, split="test")

    _step(steps, "fairness", _fairness)

    # ── 7. PDF report ────────────────────────────────────────────────────────
    def _report() -> Any:
        from ..autoreport.report_pdf import generate_report
        return generate_report(cfg, title=title, author=author)

    report_result = _step(steps, "generate_report", _report)

    # ── 8. PPTX slides ───────────────────────────────────────────────────────
    def _slides() -> Any:
        from ..autoreport.slides_pptx import generate_slides
        return generate_slides(cfg, title=title, author=author)

    slides_result = _step(steps, "generate_slides", _slides)

    # ── 9. grading / rubric self-check ───────────────────────────────────────
    # Repo root: src/resume_screener/automation/autopilot.py -> parents[3].
    repo_root = Path(__file__).resolve().parents[3]

    def _checklist() -> Any:
        from ..grading.checklist import build_checklist
        return build_checklist(repo_root)

    checklist_result = _step(steps, "grading_checklist", _checklist)

    # ── 10. submission bundle (manifest + copied artifacts + zip) ────────────
    submission_dir = artifacts_dir() / "submission" / f"submission-{stamp}"
    submission_zip: Optional[str] = None
    manifest_path: Optional[str] = None

    def _bundle() -> Dict[str, Any]:
        nonlocal submission_zip, manifest_path
        submission_dir.mkdir(parents=True, exist_ok=True)

        # Copy the report + slides into the bundle (graceful if missing).
        report_name = _copy_into(_coerce_path(report_result), submission_dir)
        slides_name = _copy_into(_coerce_path(slides_result), submission_dir)

        # Assemble the manifest. Only aggregate metadata — never resume text.
        manifest: Dict[str, Any] = {
            "project_title": title,
            "author": author,
            "api_version": getattr(cfg.serving, "api_version", None),
            "generated_at": utc_now_iso(),
            "stamp": stamp,
            "repo_root": str(repo_root),
            "artifacts": {
                "report_pdf": report_name,
                "slides_pptx": slides_name,
                "autopilot_run_dir": str(out_dir),
            },
            "evaluation_summary": (
                eval_result.get("summary") if isinstance(eval_result, dict) else None
            ),
            "transformer_lift_macro_f1": (
                eval_result.get("transformer_lift_macro_f1")
                if isinstance(eval_result, dict)
                else None
            ),
            "grading_checklist": checklist_result,
            "steps": steps,
        }

        manifest_file = submission_dir / "submission_manifest.json"
        manifest_file.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )
        manifest_path = str(manifest_file)

        # Zip the whole bundle alongside the directory.
        zip_file = submission_dir.parent / f"submission-{stamp}.zip"
        if _zip_dir(submission_dir, zip_file):
            submission_zip = str(zip_file)

        return {
            "submission_dir": str(submission_dir),
            "manifest_path": manifest_path,
            "report_pdf": report_name,
            "slides_pptx": slides_name,
            "submission_zip": submission_zip,
        }

    _step(steps, "submission_bundle", _bundle)

    # ── final summary ────────────────────────────────────────────────────────
    n_ok = sum(1 for s in steps if s.get("status") == "ok")
    n_err = sum(1 for s in steps if s.get("status") == "error")
    n_skip = sum(1 for s in steps if s.get("status") == "skipped")

    summary: Dict[str, Any] = {
        "stamp": stamp,
        "title": title,
        "author": author,
        "ok": n_err == 0,
        "counts": {"ok": n_ok, "error": n_err, "skipped": n_skip, "total": len(steps)},
        "steps": steps,
        "submission_dir": str(submission_dir),
        "submission_zip": submission_zip,
        "manifest_path": manifest_path,
        "run_dir": str(out_dir),
    }

    # Persist the autopilot's own summary for replay / debugging (best-effort).
    try:
        (out_dir / "autopilot.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("autopilot: could not write autopilot.json: %s", exc)

    logger.info("autopilot: done — %d ok / %d error / %d skipped", n_ok, n_err, n_skip)
    return summary

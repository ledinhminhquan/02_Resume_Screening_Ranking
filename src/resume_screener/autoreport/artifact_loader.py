"""Gather the latest analysis artifacts for the auto-generated report/deck.

The autopilot writes each analysis pass into its own timestamped run directory
under :func:`run_dir` using the convention::

    runs/<kind>-<utc_stamp()>/<name>.json

where ``<kind>`` is one of ``eval`` / ``benchmark`` / ``error_analysis`` /
``fairness`` and ``<name>.json`` is that pass's single JSON payload
(``eval.json`` for the evaluator, or some ``<something>.json`` for the others).

This module exposes two small, dependency-free helpers used by the PDF/PPTX
builders:

* :func:`load_latest` — find the newest ``<kind>-*`` run dir and load its JSON.
* :func:`load_all_artifacts` — load every kind plus the latest classifier model
  metadata, returning ``None`` for anything that is missing.

Everything here degrades gracefully: a missing directory, an unreadable file,
or malformed JSON yields ``None`` (or ``{}`` for model metadata) and a logged
warning rather than an exception, so the report generator can always run.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

from ..config import model_dir, run_dir
from ..logging_utils import get_logger
from ..models.model_registry import load_model_metadata, resolve_latest

logger = get_logger(__name__)

# The kinds of artifact run-directories we know how to harvest.
ARTIFACT_KINDS = ("eval", "benchmark", "error_analysis", "fairness")


# ─────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────────────────

def _latest_run_dir(kind: str) -> Optional[Path]:
    """Return the newest ``run_dir()/<kind>-*`` directory, or ``None``.

    Selection is by directory name (descending). Because the suffix is a
    fixed-width, zero-padded ``utc_stamp()`` (``YYYYMMDD-HHMMSS``), lexical
    ordering matches chronological ordering, so the last name is the newest.
    """
    try:
        base = run_dir()
    except Exception as exc:  # pragma: no cover - config should not fail
        logger.warning("Could not resolve run_dir(): %s", exc)
        return None

    if not base.exists() or not base.is_dir():
        logger.debug("Run directory does not exist: %s", base)
        return None

    prefix = f"{kind}-"
    candidates = []
    try:
        for child in base.iterdir():
            # Match "<kind>-<stamp>" dirs only; ignore unrelated runs/files.
            if child.is_dir() and child.name.startswith(prefix):
                candidates.append(child)
    except OSError as exc:
        logger.warning("Failed listing run directory %s: %s", base, exc)
        return None

    if not candidates:
        logger.debug("No '%s*' run directories under %s", prefix, base)
        return None

    # Newest by name == newest by timestamp (see docstring).
    return sorted(candidates, key=lambda p: p.name)[-1]


def _pick_json_file(directory: Path, kind: str) -> Optional[Path]:
    """Pick the single JSON payload inside an artifact run directory.

    Preference order:
        1. ``<kind>.json`` (e.g. ``eval.json``) — the canonical name.
        2. The only ``*.json`` file present, if there is exactly one.
        3. The newest ``*.json`` file (by name) as a last resort.
    """
    try:
        json_files = sorted(
            (p for p in directory.iterdir() if p.is_file() and p.suffix == ".json"),
            key=lambda p: p.name,
        )
    except OSError as exc:
        logger.warning("Failed listing artifact directory %s: %s", directory, exc)
        return None

    if not json_files:
        logger.warning("No JSON file found in artifact directory %s", directory)
        return None

    # 1) Canonical "<kind>.json".
    canonical = directory / f"{kind}.json"
    if canonical in json_files:
        return canonical

    # 2) Exactly one JSON — unambiguous.
    if len(json_files) == 1:
        return json_files[0]

    # 3) Fall back to the newest by name and warn about the ambiguity.
    logger.warning(
        "Multiple JSON files in %s (%s); using newest by name.",
        directory,
        ", ".join(p.name for p in json_files),
    )
    return json_files[-1]


def _read_json(path: Path) -> Optional[dict]:
    """Read + parse a JSON file, returning ``None`` on any failure."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        logger.warning("Could not read artifact file %s: %s", path, exc)
        return None

    try:
        data = json.loads(text)
    except (json.JSONDecodeError, ValueError) as exc:
        logger.warning("Malformed JSON in artifact file %s: %s", path, exc)
        return None

    if not isinstance(data, dict):
        # All known artifacts are JSON objects; wrap anything else defensively.
        logger.warning(
            "Artifact %s did not contain a JSON object (got %s); wrapping.",
            path,
            type(data).__name__,
        )
        return {"value": data}
    return data


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def load_latest(kind: str) -> Optional[Dict[str, Any]]:
    """Load the JSON from the newest ``run_dir()/<kind>-*/`` directory.

    Parameters
    ----------
    kind:
        One of ``'eval'``, ``'benchmark'``, ``'error_analysis'``,
        ``'fairness'``. (Any other value is accepted and looked up by the same
        ``<kind>-*`` convention, but a warning is logged.)

    Returns
    -------
    dict | None
        The parsed JSON payload, or ``None`` if no matching run directory
        exists, the directory holds no JSON, or the JSON is unreadable.
    """
    if kind not in ARTIFACT_KINDS:
        logger.warning(
            "load_latest called with unknown kind %r (known: %s)",
            kind,
            ", ".join(ARTIFACT_KINDS),
        )

    directory = _latest_run_dir(kind)
    if directory is None:
        return None

    json_path = _pick_json_file(directory, kind)
    if json_path is None:
        return None

    data = _read_json(json_path)
    if data is not None:
        logger.info("Loaded '%s' artifact <- %s", kind, json_path)
    return data


def _load_model_metadata() -> Optional[Dict[str, Any]]:
    """Load metadata for the latest classifier model, or ``None``.

    Mirrors how the serving API resolves the active model:
    ``load_model_metadata(resolve_latest(model_dir() / 'classifier'))``.
    Returns ``None`` when no metadata file is present so callers can treat it
    uniformly with the other (optional) artifacts.
    """
    try:
        classifier_base = model_dir() / "classifier"
        resolved = resolve_latest(classifier_base)
        metadata = load_model_metadata(resolved)
    except Exception as exc:  # be maximally defensive — never crash the report
        logger.warning("Could not load classifier model metadata: %s", exc)
        return None

    if not metadata:
        logger.debug("No model metadata found under %s", classifier_base)
        return None

    logger.info("Loaded classifier model metadata <- %s", resolved)
    return metadata


def load_all_artifacts() -> Dict[str, Any]:
    """Load every known artifact kind plus the latest model metadata.

    Returns
    -------
    dict
        Always has the keys ``eval``, ``benchmark``, ``error_analysis``,
        ``fairness`` and ``model_metadata``. Each value is the loaded payload,
        or ``None`` if that artifact could not be found/loaded. This lets the
        report builder render partial output even when only some passes ran.
    """
    artifacts: Dict[str, Any] = {kind: load_latest(kind) for kind in ARTIFACT_KINDS}
    artifacts["model_metadata"] = _load_model_metadata()

    present = [k for k, v in artifacts.items() if v]
    logger.info(
        "Collected %d/%d artifacts for report (present: %s)",
        len(present),
        len(artifacts),
        ", ".join(present) or "none",
    )
    return artifacts


__all__ = ["load_latest", "load_all_artifacts"]

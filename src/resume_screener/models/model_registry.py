"""Model versioning + metadata utilities.

Every trained model directory gets a ``model_metadata.json`` (training config
subset, dataset info, metric snapshot, environment versions and git commit) and
a ``label_map.json``. This satisfies the assignment's *model versioning*
requirement and makes inference reproducible: the API echoes these versions in
every response.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
from pathlib import Path
from typing import Any, Dict, Optional

from ..logging_utils import get_logger, utc_now_iso

logger = get_logger(__name__)

METADATA_FILE = "model_metadata.json"
LABEL_MAP_FILE = "label_map.json"


# ─────────────────────────────────────────────────────────────────────────────
# Path resolution
# ─────────────────────────────────────────────────────────────────────────────

def resolve_latest(base_dir: str | Path) -> Path:
    """Resolve the directory that actually holds weights.

    Preference order: ``base_dir/latest`` → newest timestamped subdir →
    ``base_dir`` itself (if it directly contains a model).
    """
    base = Path(base_dir)
    latest = base / "latest"
    if latest.exists():
        return latest
    if base.exists():
        subdirs = sorted([p for p in base.iterdir() if p.is_dir()], key=lambda p: p.name)
        if subdirs:
            return subdirs[-1]
    return base


def has_model(model_dir: str | Path) -> bool:
    """True if ``model_dir`` looks like a saved HF model."""
    d = Path(model_dir)
    return any((d / f).exists() for f in ("config.json", "model.safetensors", "pytorch_model.bin"))


# ─────────────────────────────────────────────────────────────────────────────
# Environment / git provenance
# ─────────────────────────────────────────────────────────────────────────────

def _pkg_version(name: str) -> Optional[str]:
    try:
        from importlib.metadata import version

        return version(name)
    except Exception:
        return None


def git_sha() -> Optional[str]:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=5,
        )
        if out.returncode == 0:
            return out.stdout.strip()
    except Exception:
        pass
    return None


def environment_snapshot() -> Dict[str, Any]:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": _pkg_version("torch"),
        "transformers": _pkg_version("transformers"),
        "datasets": _pkg_version("datasets"),
        "sentence_transformers": _pkg_version("sentence-transformers"),
        "scikit_learn": _pkg_version("scikit-learn"),
        "git_sha": git_sha(),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Metadata / label-map IO
# ─────────────────────────────────────────────────────────────────────────────

def save_model_metadata(
    model_dir: str | Path,
    *,
    base_model: str,
    task: str,
    config_subset: Dict[str, Any],
    dataset_info: Dict[str, Any],
    metrics: Optional[Dict[str, Any]] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Path:
    d = Path(model_dir)
    d.mkdir(parents=True, exist_ok=True)
    meta = {
        "created_at": utc_now_iso(),
        "task": task,
        "base_model": base_model,
        "version": (extra or {}).get("version", "1.0.0"),
        "config": config_subset,
        "dataset": dataset_info,
        "metrics": metrics or {},
        "environment": environment_snapshot(),
    }
    if extra:
        meta.update({k: v for k, v in extra.items() if k != "version"})
    path = d / METADATA_FILE
    path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Wrote model metadata -> %s", path)
    return path


def load_model_metadata(model_dir: str | Path) -> Dict[str, Any]:
    path = Path(model_dir) / METADATA_FILE
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def write_label_map(model_dir: str | Path, label2id: Dict[str, int], id2label: Dict[int, str]) -> None:
    d = Path(model_dir)
    d.mkdir(parents=True, exist_ok=True)
    payload = {"label2id": label2id, "id2label": {str(k): v for k, v in id2label.items()}}
    (d / LABEL_MAP_FILE).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def read_label_map(model_dir: str | Path):
    path = Path(model_dir) / LABEL_MAP_FILE
    if not path.exists():
        return None, None
    payload = json.loads(path.read_text(encoding="utf-8"))
    label2id = {k: int(v) for k, v in payload["label2id"].items()}
    id2label = {int(k): v for k, v in payload["id2label"].items()}
    return label2id, id2label


__all__ = [
    "resolve_latest",
    "has_model",
    "save_model_metadata",
    "load_model_metadata",
    "write_label_map",
    "read_label_map",
    "environment_snapshot",
    "git_sha",
    "METADATA_FILE",
    "LABEL_MAP_FILE",
]

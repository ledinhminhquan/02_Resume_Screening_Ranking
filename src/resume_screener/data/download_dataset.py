"""Download + prepare datasets (no large data committed to Git).

Pulls the three public datasets from the Hugging Face Hub, runs the cleaning /
splitting pipeline and writes processed splits as Parquet under
``<data_dir>/processed/`` so training/eval can reload them quickly. The raw
downloads are cached under ``HF_HOME``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from ..config import AppConfig, DataConfig, data_dir, ensure_dirs
from ..logging_utils import get_logger

logger = get_logger(__name__)


def _processed_dir() -> Path:
    d = data_dir() / "processed"
    d.mkdir(parents=True, exist_ok=True)
    return d


def download_classification(cfg: Optional[DataConfig] = None, anonymize: bool = True) -> dict:
    from .dataset import load_classification_dataset

    cfg = cfg or DataConfig()
    data = load_classification_dataset(cfg, anonymize_text=anonymize)
    out = _processed_dir()
    for name, ds in (("train", data.train), ("val", data.val), ("test", data.test)):
        ds.to_parquet(str(out / f"classification_{name}.parquet"))
    import json
    (out / "classification_labels.json").write_text(
        json.dumps({"label2id": data.label2id, "id2label": {str(k): v for k, v in data.id2label.items()}}, indent=2),
        encoding="utf-8",
    )
    logger.info("Classification ready: %d labels, train=%d", data.num_labels, len(data.train))
    return {"num_labels": data.num_labels, "train": len(data.train), "val": len(data.val), "test": len(data.test)}


def download_matching(cfg: Optional[DataConfig] = None, anonymize: bool = True) -> dict:
    from .dataset import load_matching_dataset

    cfg = cfg or DataConfig()
    data = load_matching_dataset(cfg, anonymize_text=anonymize)
    out = _processed_dir()
    for name, ds in (("train", data.train), ("val", data.val), ("test", data.test)):
        ds.to_parquet(str(out / f"matching_{name}.parquet"))
    logger.info("Matching ready: labels=%s train=%d", list(data.label2id), len(data.train))
    return {"labels": list(data.label2id), "train": len(data.train), "test": len(data.test)}


def download_skills(cfg: Optional[DataConfig] = None) -> dict:
    from datasets import load_dataset

    cfg = cfg or DataConfig()
    ds = load_dataset(cfg.skills_dataset)
    out = _processed_dir()
    for split in ds:
        ds[split].to_parquet(str(out / f"skills_{split}.parquet"))
    logger.info("Skills dataset cached: %s", {s: len(ds[s]) for s in ds})
    return {s: len(ds[s]) for s in ds}


def download_task(task: str, anonymize: bool = True) -> dict:
    ensure_dirs()
    cfg = DataConfig()
    if task == "classification":
        return download_classification(cfg, anonymize)
    if task == "matching":
        return download_matching(cfg, anonymize)
    if task == "skills":
        return download_skills(cfg)
    raise ValueError(f"Unknown task: {task}")


def download_all(anonymize: bool = True) -> dict:
    out = {}
    for task in ("classification", "matching", "skills"):
        try:
            out[task] = download_task(task, anonymize=anonymize)
        except Exception as exc:  # one dataset down shouldn't block the others
            logger.warning("Download failed for %s: %s", task, exc)
            out[task] = {"error": str(exc)}
    return out


if __name__ == "__main__":
    import argparse, json

    ap = argparse.ArgumentParser(description="Download + prepare datasets")
    ap.add_argument("--task", choices=["all", "classification", "matching", "skills"], default="all")
    ap.add_argument("--no-anonymize", action="store_true")
    a = ap.parse_args()
    res = download_all(anonymize=not a.no_anonymize) if a.task == "all" else download_task(a.task, anonymize=not a.no_anonymize)
    print(json.dumps(res, indent=2))

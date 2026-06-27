"""Fine-tune the ranking models on the resume↔JD fit dataset.

* **Bi-encoder** (`BAAI/bge-base-en-v1.5`) with ``MultipleNegativesRankingLoss``
  on (JD, fitting-resume) positive pairs and large in-batch negatives — the
  contrastive setup that makes retrieval embeddings discriminative.
* **Cross-encoder** (`BAAI/bge-reranker-v2-m3`) fine-tuned as a binary relevance
  scorer on labelled (resume, JD) pairs.

Both default to the pretrained checkpoints, so fine-tuning is an *optional*
quality upgrade. Uses the modern sentence-transformers v3+ Trainer API and
degrades gracefully if the library/version differs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

from ..config import AppConfig
from ..data.dataset import load_matching_dataset
from ..logging_utils import get_logger

logger = get_logger(__name__)

_POSITIVE_LABELS = {"Good Fit", "Potential Fit"}


def train_bi_encoder(cfg: AppConfig, limit: Optional[int] = None) -> Dict:
    from datasets import Dataset
    from sentence_transformers import (SentenceTransformer, SentenceTransformerTrainer,
                                       SentenceTransformerTrainingArguments, losses)
    from sentence_transformers.training_args import BatchSamplers

    rcfg = cfg.ranker
    data = load_matching_dataset(cfg.data)
    id2label = data.id2label

    def _pairs(ds):
        anchors, positives = [], []
        for ex in ds:
            if id2label.get(ex["label"], "") in _POSITIVE_LABELS:
                anchors.append(ex["jd_text"])
                positives.append(ex["resume_text"])
        return Dataset.from_dict({"anchor": anchors, "positive": positives})

    train_pairs = _pairs(data.train)
    if limit:
        train_pairs = train_pairs.select(range(min(limit, len(train_pairs))))
    logger.info("Bi-encoder training pairs: %d", len(train_pairs))

    model = SentenceTransformer(rcfg.bi_encoder_model)
    loss = losses.MultipleNegativesRankingLoss(model)
    out_dir = Path(rcfg.output_dir) / "bi_encoder"

    args = SentenceTransformerTrainingArguments(
        output_dir=str(out_dir),
        num_train_epochs=rcfg.num_train_epochs,
        per_device_train_batch_size=rcfg.train_batch_size,
        learning_rate=rcfg.learning_rate,
        warmup_ratio=rcfg.warmup_ratio,
        batch_sampler=BatchSamplers.NO_DUPLICATES,
        bf16=_bf16(),
        logging_steps=50,
        save_strategy="epoch",
        save_total_limit=1,
        report_to="none",
    )
    trainer = SentenceTransformerTrainer(model=model, args=args, train_dataset=train_pairs, loss=loss)
    trainer.train()
    final = out_dir / "latest"
    model.save(str(final))
    logger.info("Saved fine-tuned bi-encoder -> %s", final)
    return {"model_dir": str(final), "n_pairs": len(train_pairs)}


def train_cross_encoder(cfg: AppConfig, limit: Optional[int] = 4000) -> Dict:
    """Best-effort cross-encoder fine-tune (binary relevance)."""
    try:
        from sentence_transformers import CrossEncoder, InputExample
        from torch.utils.data import DataLoader
    except Exception as exc:
        logger.warning("sentence-transformers CrossEncoder unavailable (%s).", exc)
        return {"skipped": True}

    rcfg = cfg.ranker
    data = load_matching_dataset(cfg.data)
    id2label = data.id2label
    samples = []
    for i, ex in enumerate(data.train):
        if limit and i >= limit:
            break
        label = 1.0 if id2label.get(ex["label"], "") in _POSITIVE_LABELS else 0.0
        samples.append(InputExample(texts=[ex["resume_text"][:2000], ex["jd_text"][:2000]], label=label))

    try:
        model = CrossEncoder(rcfg.cross_encoder_model, num_labels=1)
        loader = DataLoader(samples, shuffle=True, batch_size=16)
        out_dir = Path(rcfg.output_dir) / "cross_encoder" / "latest"
        out_dir.mkdir(parents=True, exist_ok=True)
        model.fit(train_dataloader=loader, epochs=1, warmup_steps=100, output_path=str(out_dir))
        logger.info("Saved fine-tuned cross-encoder -> %s", out_dir)
        return {"model_dir": str(out_dir), "n_samples": len(samples)}
    except Exception as exc:
        logger.warning("Cross-encoder fine-tune failed (%s); use the pretrained reranker.", exc)
        return {"skipped": True, "error": str(exc)}


def _bf16() -> bool:
    try:
        import torch
        return torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    except Exception:
        return False


__all__ = ["train_bi_encoder", "train_cross_encoder"]

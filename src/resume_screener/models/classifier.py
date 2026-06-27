"""Transformer resume classifier — inference wrapper + model builder.

The *training* loop lives in ``training/train_classifier.py``; this module owns
loading a trained model and running predictions, plus a helper that builds the
``(model, tokenizer)`` pair used during training (so freezing / attention
backend / label maps are configured in exactly one place).

Heavy deps (torch / transformers) are imported lazily so the package remains
importable in a minimal environment (e.g. the rule-based CPU agent).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from ..config import ClassifierConfig
from ..logging_utils import get_logger
from .model_registry import load_model_metadata, read_label_map, resolve_latest, has_model

logger = get_logger(__name__)


@dataclass
class ClassifierPrediction:
    category: str
    confidence: float
    topk: List[tuple]


# ─────────────────────────────────────────────────────────────────────────────
# Model builder (used by the trainer)
# ─────────────────────────────────────────────────────────────────────────────

def _select_attn_impl(requested: str) -> str:
    """Return a usable attention implementation, degrading flash_attention_2→sdpa→eager."""
    if requested == "flash_attention_2":
        try:
            import flash_attn  # noqa: F401  type: ignore
            return "flash_attention_2"
        except Exception:
            logger.info("flash-attn not available; falling back to sdpa")
            return "sdpa"
    return requested or "sdpa"


def build_model_and_tokenizer(cfg: ClassifierConfig, num_labels: int, id2label: Dict[int, str], label2id: Dict[str, int]):
    """Instantiate the HF model + tokenizer for fine-tuning."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    attn = _select_attn_impl(cfg.attn_implementation)
    dtype = torch.bfloat16 if cfg.bf16 else (torch.float16 if cfg.fp16 else None)
    try:
        model = AutoModelForSequenceClassification.from_pretrained(
            cfg.model_name,
            num_labels=num_labels,
            id2label=id2label,
            label2id=label2id,
            attn_implementation=attn,
            torch_dtype=dtype,
        )
    except (TypeError, ValueError, ImportError) as exc:
        logger.warning("attn_implementation=%s unsupported (%s); retrying with defaults", attn, exc)
        model = AutoModelForSequenceClassification.from_pretrained(
            cfg.model_name, num_labels=num_labels, id2label=id2label, label2id=label2id,
        )

    _maybe_freeze(model, cfg)
    return model, tokenizer


def _maybe_freeze(model, cfg: ClassifierConfig) -> None:
    """Freeze embeddings + the lowest ``freeze_bottom_layers`` encoder layers.

    Strong regulariser for the tiny (~2.5k row) dataset. We locate the encoder
    layer list generically across architectures (BERT/ModernBERT/DeBERTa).
    """
    if not cfg.freeze_embeddings and cfg.freeze_bottom_layers <= 0:
        return
    frozen = 0
    base = getattr(model, model.base_model_prefix, model)
    # embeddings
    if cfg.freeze_embeddings:
        emb = getattr(base, "embeddings", None)
        if emb is not None:
            for p in emb.parameters():
                p.requires_grad = False
                frozen += 1
    # encoder layers (try common attribute paths)
    layers = None
    for path in ("encoder.layer", "encoder.layers", "layers", "transformer.layer"):
        obj = base
        ok = True
        for part in path.split("."):
            obj = getattr(obj, part, None)
            if obj is None:
                ok = False
                break
        if ok and obj is not None:
            layers = obj
            break
    if layers is not None and cfg.freeze_bottom_layers > 0:
        for layer in list(layers)[: cfg.freeze_bottom_layers]:
            for p in layer.parameters():
                p.requires_grad = False
                frozen += 1
    logger.info("Froze %d parameter groups (embeddings + bottom %d layers)", frozen, cfg.freeze_bottom_layers)


# ─────────────────────────────────────────────────────────────────────────────
# Inference wrapper
# ─────────────────────────────────────────────────────────────────────────────

class ResumeClassifier:
    """Load a fine-tuned classifier and predict categories with confidences."""

    def __init__(self, model_dir: str | Path, max_length: int = 1024, device: Optional[str] = None):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.model_dir = resolve_latest(model_dir)
        if not has_model(self.model_dir):
            raise FileNotFoundError(
                f"No fine-tuned classifier found at {self.model_dir}. "
                "Train one (`resume-screener train-classifier`) or use the TF-IDF baseline."
            )
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir))
        self.model = AutoModelForSequenceClassification.from_pretrained(str(self.model_dir)).to(self.device)
        self.model.eval()
        self.max_length = max_length

        label2id, id2label = read_label_map(self.model_dir)
        self.id2label = id2label or {int(k): v for k, v in self.model.config.id2label.items()}
        meta = load_model_metadata(self.model_dir)
        self.version = meta.get("version", "1.0.0")
        self.base_model = meta.get("base_model", self.model.config._name_or_path)

    @classmethod
    def from_config(cls, cfg: ClassifierConfig, device: Optional[str] = None) -> "ResumeClassifier":
        return cls(cfg.output_dir, max_length=cfg.max_length, device=device)

    def predict(self, texts: List[str], batch_size: int = 16, k: int = 5) -> List[ClassifierPrediction]:
        import torch

        results: List[ClassifierPrediction] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            enc = self.tokenizer(
                batch, truncation=True, max_length=self.max_length,
                padding=True, return_tensors="pt",
            ).to(self.device)
            with torch.no_grad():
                logits = self.model(**enc).logits
                probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
            for row in probs:
                order = row.argsort()[::-1]
                topk = [(self.id2label[int(i)], float(row[int(i)])) for i in order[:k]]
                results.append(ClassifierPrediction(topk[0][0], topk[0][1], topk))
        return results

    def predict_one(self, text: str, k: int = 5) -> ClassifierPrediction:
        return self.predict([text], k=k)[0]


__all__ = [
    "ResumeClassifier",
    "ClassifierPrediction",
    "build_model_and_tokenizer",
]

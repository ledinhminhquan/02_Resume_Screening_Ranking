"""Typed configuration objects + YAML loader for the whole system.

A single source of truth for hyperparameters and paths. Every component
(training, inference, agent, API, autopilot) reads its settings from one of the
dataclasses below. Configs are loaded from YAML files in ``configs/`` and may be
overridden by environment variables (so we never hard-code paths or secrets).

Environment overrides (highest priority)
---------------------------------------
* ``RESUME_ARTIFACTS_DIR``  – base dir for data/models/runs (Drive on Colab)
* ``RESUME_MODEL_DIR``      – where trained models live / are loaded from
* ``RESUME_RUN_DIR``        – where eval/benchmark/analysis JSON is written
* ``RESUME_DATA_DIR``       – where processed datasets live
* ``HF_HOME``               – HuggingFace cache (redirected to Drive on Colab)
* ``RESUME_LLM_API_KEY``    – optional key for the LLM orchestrator (never committed)
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


# ─────────────────────────────────────────────────────────────────────────────
# Path resolution helpers
# ─────────────────────────────────────────────────────────────────────────────

def _env(key: str, default: Optional[str] = None) -> Optional[str]:
    val = os.environ.get(key)
    return val if val not in (None, "") else default


def artifacts_dir() -> Path:
    """Base directory for all artifacts (defaults to ``./artifacts``)."""
    return Path(_env("RESUME_ARTIFACTS_DIR", "artifacts")).expanduser()


def data_dir() -> Path:
    return Path(_env("RESUME_DATA_DIR", str(artifacts_dir() / "data"))).expanduser()


def model_dir() -> Path:
    return Path(_env("RESUME_MODEL_DIR", str(artifacts_dir() / "models"))).expanduser()


def run_dir() -> Path:
    return Path(_env("RESUME_RUN_DIR", str(artifacts_dir() / "runs"))).expanduser()


# ─────────────────────────────────────────────────────────────────────────────
# Sub-configs
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class DataConfig:
    """Dataset identifiers and split settings.

    All three datasets are public Hugging Face mirrors (verified):
      * classification: ``opensporks/resumes`` (CC0-1.0)
      * matching:       ``cnamuangtoun/resume-job-description-fit``
      * skills:         ``jjzha/skillspan`` (CC-BY-4.0)
    """
    # --- classification (resume -> job category) ---
    classification_dataset: str = "opensporks/resumes"
    text_column: str = "Resume_str"
    label_column: str = "Category"
    # --- matching (resume <-> job description fit) ---
    matching_dataset: str = "cnamuangtoun/resume-job-description-fit"
    matching_resume_column: str = "resume_text"
    matching_jd_column: str = "job_description_text"
    matching_label_column: str = "label"
    # --- skills (token classification) ---
    skills_dataset: str = "jjzha/skillspan"
    # --- splitting ---
    val_size: float = 0.1
    test_size: float = 0.1
    seed: int = 42
    stratify: bool = True
    max_chars: int = 20000  # truncate absurdly long resumes before tokenisation
    processed_subdir: str = "processed"

    @property
    def processed_path(self) -> Path:
        return data_dir() / self.processed_subdir


@dataclass
class ClassifierConfig:
    """Fine-tuning config for the transformer resume classifier.

    Defaults target the **best accuracy/overfitting trade-off** on the small
    (~2.5k row) resume dataset: ModernBERT-base (long-context, well-regularised)
    rather than -large, plus early stopping, weight decay and label smoothing.
    Switch ``model_name`` to ``answerdotai/ModernBERT-large`` for max capacity
    once you add augmentation / k-fold (see docs/model_selection.md).
    """
    model_name: str = "answerdotai/ModernBERT-base"
    max_length: int = 1024            # resumes are long; ModernBERT supports up to 8192
    num_train_epochs: float = 5.0
    learning_rate: float = 2.0e-5     # conservative LR + layer freezing for the tiny dataset
    per_device_train_batch_size: int = 16   # small effective batch acts as a regulariser
    per_device_eval_batch_size: int = 32
    gradient_accumulation_steps: int = 1
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    label_smoothing_factor: float = 0.1
    lr_scheduler_type: str = "linear"
    # regularisation / anti-overfitting (the dominant concern at ~2.5k rows)
    early_stopping_patience: int = 3
    early_stopping_threshold: float = 0.0
    metric_for_best_model: str = "eval_macro_f1"
    greater_is_better: bool = True
    freeze_embeddings: bool = True
    freeze_bottom_layers: int = 6     # freeze the lowest N transformer layers
    layerwise_lr_decay: float = 0.0   # 0 = off; e.g. 0.9 enables LLRD
    use_class_weights: bool = True    # class-balanced loss for the long-tailed labels
    n_splits_cv: int = 5              # stratified k-fold for the headline metric (optional)
    # precision / performance (auto-tuned by the H100 profile cell)
    bf16: bool = True
    fp16: bool = False
    gradient_checkpointing: bool = False
    torch_compile: bool = False
    attn_implementation: str = "sdpa"  # "flash_attention_2" if available, else "sdpa"
    dataloader_num_workers: int = 2
    seed: int = 42
    output_subdir: str = "classifier"

    @property
    def output_dir(self) -> Path:
        return model_dir() / self.output_subdir


@dataclass
class RankerConfig:
    """Semantic matcher: bi-encoder for retrieval + cross-encoder for reranking."""
    bi_encoder_model: str = "BAAI/bge-base-en-v1.5"
    cross_encoder_model: str = "BAAI/bge-reranker-v2-m3"
    # lighter, CPU-friendly fallbacks (used by the demo when GPU is absent)
    bi_encoder_fallback: str = "sentence-transformers/all-MiniLM-L6-v2"
    cross_encoder_fallback: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    max_length: int = 512
    train_batch_size: int = 32
    num_train_epochs: int = 2
    learning_rate: float = 2.0e-5
    warmup_ratio: float = 0.1
    use_cross_encoder_rerank: bool = True
    bge_query_instruction: str = "Represent this sentence for searching relevant passages: "
    output_subdir: str = "ranker"

    @property
    def output_dir(self) -> Path:
        return model_dir() / self.output_subdir


@dataclass
class SkillConfig:
    """Skill / knowledge extraction (token classification)."""
    skill_model: str = "jjzha/jobbert_skill_extraction"
    knowledge_model: str = "jjzha/jobbert_knowledge_extraction"
    max_length: int = 256
    aggregation: str = "simple"  # HF pipeline aggregation strategy


@dataclass
class AgentConfig:
    """Agentic screening thresholds + optional LLM orchestrator settings."""
    # decision policy thresholds (on the 0..1 match score)
    shortlist_threshold: float = 0.62
    reject_threshold: float = 0.35
    # confidence below which the agent asks a clarifying question / routes to review
    low_confidence_threshold: float = 0.45
    max_clarifying_questions: int = 3
    # gap analysis
    critical_gap_severity: float = 0.7
    # orchestrator: "rule" (deterministic, no API) | "llm" (optional)
    orchestrator: str = "rule"
    llm_provider: str = "anthropic"          # used only when orchestrator == "llm"
    llm_model: str = "claude-haiku-4-5-20251001"
    llm_api_key_env: str = "RESUME_LLM_API_KEY"
    llm_max_tokens: int = 512


@dataclass
class ServingConfig:
    """Inference / API serving config."""
    model_dir: Optional[str] = None      # defaults to ClassifierConfig.output_dir/latest
    threshold: float = 0.5
    log_predictions: bool = True
    prediction_log_subdir: str = "inference_logs"
    api_title: str = "Resume Screening & Ranking API"
    api_version: str = "1.0.0"
    max_batch_resumes: int = 200

    @property
    def prediction_log_path(self) -> Path:
        return run_dir() / self.prediction_log_subdir / "predictions.jsonl"


@dataclass
class AppConfig:
    """Top-level config aggregating every sub-config."""
    project_title: str = "Resume Screening & Ranking System"
    author: str = "Le Dinh Minh Quan"
    data: DataConfig = field(default_factory=DataConfig)
    classifier: ClassifierConfig = field(default_factory=ClassifierConfig)
    ranker: RankerConfig = field(default_factory=RankerConfig)
    skills: SkillConfig = field(default_factory=SkillConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    serving: ServingConfig = field(default_factory=ServingConfig)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ─────────────────────────────────────────────────────────────────────────────
# Loading
# ─────────────────────────────────────────────────────────────────────────────

_SECTION_TYPES = {
    "data": DataConfig,
    "classifier": ClassifierConfig,
    "ranker": RankerConfig,
    "skills": SkillConfig,
    "agent": AgentConfig,
    "serving": ServingConfig,
}


def _build_section(cls, raw: Optional[Dict[str, Any]]):
    """Instantiate a dataclass from a dict, ignoring unknown keys (forward-compat)."""
    raw = raw or {}
    known = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
    filtered = {k: v for k, v in raw.items() if k in known}
    return cls(**filtered)


def load_config(path: Optional[str | os.PathLike] = None) -> AppConfig:
    """Load an :class:`AppConfig` from a YAML file (or defaults if ``path`` is None).

    Unknown YAML keys are ignored so configs stay forward-compatible. Missing
    sections fall back to dataclass defaults.
    """
    raw: Dict[str, Any] = {}
    if path is not None:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Config file not found: {p}")
        raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}

    top = {k: raw[k] for k in ("project_title", "author") if k in raw}
    sections = {name: _build_section(cls, raw.get(name)) for name, cls in _SECTION_TYPES.items()}
    return AppConfig(**top, **sections)


def save_config(cfg: AppConfig, path: str | os.PathLike) -> None:
    """Persist a config back to YAML (used to snapshot the exact run settings)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False, allow_unicode=True), encoding="utf-8")


def ensure_dirs() -> Dict[str, Path]:
    """Create the standard artifact directories and return them."""
    dirs = {
        "artifacts": artifacts_dir(),
        "data": data_dir(),
        "models": model_dir(),
        "runs": run_dir(),
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    return dirs


__all__ = [
    "DataConfig",
    "ClassifierConfig",
    "RankerConfig",
    "SkillConfig",
    "AgentConfig",
    "ServingConfig",
    "AppConfig",
    "load_config",
    "save_config",
    "ensure_dirs",
    "artifacts_dir",
    "data_dir",
    "model_dir",
    "run_dir",
]

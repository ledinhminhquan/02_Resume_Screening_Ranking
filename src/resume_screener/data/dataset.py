"""Dataset loading + reproducible, stratified splits.

Loads the three verified public datasets and turns them into clean, integer-
labelled splits ready for training. No large data is committed; everything is
pulled from the Hugging Face Hub on demand and cached under ``HF_HOME``.

Datasets (verified ids — see docs/data_description.md):
  * classification : ``opensporks/resumes``                 (CC0-1.0)
  * matching       : ``cnamuangtoun/resume-job-description-fit``
  * skills         : ``jjzha/skillspan``                     (CC-BY-4.0)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from ..config import DataConfig
from ..logging_utils import get_logger
from .preprocessing import clean_text, normalize_label
from .parsing import anonymize

logger = get_logger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Containers
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ClassificationData:
    """Integer-labelled classification splits + label maps."""
    train: "object"   # datasets.Dataset (columns: text, label)
    val: "object"
    test: "object"
    label2id: Dict[str, int]
    id2label: Dict[int, str]

    @property
    def num_labels(self) -> int:
        return len(self.label2id)

    @property
    def labels(self) -> List[str]:
        return [self.id2label[i] for i in range(self.num_labels)]


@dataclass
class MatchingData:
    train: "object"
    val: "object"
    test: "object"
    label2id: Dict[str, int]
    id2label: Dict[int, str]

    @property
    def num_labels(self) -> int:
        return len(self.label2id)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def build_label_maps(labels: List[str]) -> Tuple[Dict[str, int], Dict[int, str]]:
    """Deterministic label<->id maps (sorted for reproducibility)."""
    uniq = sorted(set(labels))
    label2id = {lab: i for i, lab in enumerate(uniq)}
    id2label = {i: lab for lab, i in label2id.items()}
    return label2id, id2label


def compute_class_weights(label_ids: List[int], num_labels: int):
    """Balanced class weights (np.ndarray of shape [num_labels]) for weighted loss."""
    import numpy as np
    from sklearn.utils.class_weight import compute_class_weight

    classes = np.arange(num_labels)
    present = np.array(sorted(set(label_ids)))
    weights = np.ones(num_labels, dtype="float32")
    if len(present) > 1:
        w = compute_class_weight(class_weight="balanced", classes=present, y=np.array(label_ids))
        for cls, val in zip(present, w):
            weights[int(cls)] = float(val)
    return weights


def _stratified_split(ds, label_col: str, sizes: Tuple[float, float], seed: int, stratify: bool):
    """Split a HF Dataset into (train, val, test) with optional stratification.

    ``sizes`` = (val_fraction, test_fraction) of the whole dataset.
    """
    from datasets import Dataset

    val_frac, test_frac = sizes
    test_rel = test_frac
    # First carve the test set, then carve val out of the remainder.
    strat_col = label_col if stratify else None
    d1 = ds.train_test_split(test_size=test_rel, seed=seed, stratify_by_column=strat_col)
    train_val, test = d1["train"], d1["test"]
    val_rel = val_frac / (1.0 - test_frac)
    d2 = train_val.train_test_split(test_size=val_rel, seed=seed, stratify_by_column=strat_col)
    return d2["train"], d2["test"], test


# ─────────────────────────────────────────────────────────────────────────────
# Classification dataset (resume -> job category)
# ─────────────────────────────────────────────────────────────────────────────

def load_classification_dataset(
    cfg: DataConfig,
    anonymize_text: bool = True,
    limit: Optional[int] = None,
) -> ClassificationData:
    """Load + clean + split ``opensporks/resumes`` into integer-labelled splits.

    Falls back to a built-in **synthetic** classification dataset when the Hugging Face Hub is
    unreachable (offline mode / dataset not cached) so evaluation + the autopilot degrade gracefully
    instead of hard-failing - mirroring the offline-first design of the other systems.
    """
    try:
        return _load_classification_from_hub(cfg, anonymize_text, limit)
    except Exception as exc:
        logger.warning(
            "Could not load classification dataset '%s' (%s); using the built-in SYNTHETIC "
            "classification dataset (offline fallback).", cfg.classification_dataset, exc)
        return _synthetic_classification_dataset(cfg, anonymize_text, limit)


def _load_classification_from_hub(
    cfg: DataConfig,
    anonymize_text: bool = True,
    limit: Optional[int] = None,
) -> ClassificationData:
    from datasets import ClassLabel, load_dataset

    logger.info("Loading classification dataset: %s", cfg.classification_dataset)
    raw = load_dataset(cfg.classification_dataset)
    # The dataset ships a single 'train' split.
    split_name = "train" if "train" in raw else list(raw.keys())[0]
    ds = raw[split_name]
    if limit:
        ds = ds.select(range(min(limit, len(ds))))

    text_col, label_col = cfg.text_column, cfg.label_column
    if text_col not in ds.column_names:
        raise KeyError(f"Text column '{text_col}' not in {ds.column_names}")

    def _prep(ex):
        txt = clean_text(ex[text_col], max_chars=cfg.max_chars)
        if anonymize_text:
            txt = anonymize(txt)
        return {"text": txt, "label_str": normalize_label(ex[label_col])}

    ds = ds.map(_prep, remove_columns=[c for c in ds.column_names if c not in ("text", "label_str")])
    ds = ds.filter(lambda ex: len(ex["text"].strip()) >= 30)

    label2id, id2label = build_label_maps(ds["label_str"])
    # Cast to ClassLabel so HF can stratify the split by label.
    ds = ds.map(lambda ex: {"label": label2id[ex["label_str"]]})
    ds = ds.cast_column("label", ClassLabel(names=[id2label[i] for i in range(len(id2label))]))
    ds = ds.remove_columns(["label_str"])

    train, val, test = _stratified_split(
        ds, "label", (cfg.val_size, cfg.test_size), cfg.seed, cfg.stratify
    )
    logger.info(
        "Classification splits: train=%d val=%d test=%d | %d labels",
        len(train), len(val), len(test), len(label2id),
    )
    return ClassificationData(train, val, test, label2id, id2label)


# ─────────────────────────────────────────────────────────────────────────────
# Synthetic classification dataset (offline fallback)
# ─────────────────────────────────────────────────────────────────────────────

# Distinct skill vocabularies per job category, so TF-IDF / a transformer can separate them - the
# offline stand-in for the real ``opensporks/resumes`` corpus when the Hub is unreachable.
_SYNTH_CATEGORIES: Dict[str, List[str]] = {
    "Software Engineering": ["python", "java", "microservices", "docker", "kubernetes", "rest api",
                             "backend", "git", "ci/cd", "golang", "system design", "postgresql"],
    "Data Science": ["machine learning", "pytorch", "deep learning", "nlp", "pandas", "statistics",
                     "model training", "scikit-learn", "feature engineering", "tensorflow", "sql", "experimentation"],
    "Marketing": ["seo", "campaign management", "social media", "branding", "content marketing",
                  "google analytics", "advertising", "email marketing", "copywriting", "engagement", "crm", "outreach"],
    "Finance": ["accounting", "financial analysis", "audit", "excel", "budgeting", "forecasting",
                "tax", "general ledger", "reconciliation", "valuation", "compliance", "reporting"],
    "Human Resources": ["recruiting", "onboarding", "payroll", "talent acquisition", "employee relations",
                        "benefits", "hris", "performance review", "compensation", "workforce planning", "interviewing", "retention"],
    "Design": ["ui", "ux", "figma", "photoshop", "wireframing", "prototyping", "visual design",
               "user research", "illustrator", "design systems", "typography", "interaction design"],
}

_SYNTH_TEMPLATES = [
    "{cat} professional with {yrs} years of experience. Core skills: {skills}. Recently worked on {extra}.",
    "Experienced {cat} specialist. Proficient in {skills}. Delivered projects involving {extra}.",
    "{cat} role. Strengths: {skills}. Hands-on with {extra}. Education: {edu}.",
    "Results-driven {cat} candidate skilled in {skills}, with exposure to {extra}. {edu}.",
]
_SYNTH_EDU = ["B.Sc. Computer Science", "M.Sc. Data Science", "B.A. Communications",
              "B.Sc. Finance", "M.B.A.", "B.Des. Design"]


def _synthetic_classification_dataset(
    cfg: DataConfig,
    anonymize_text: bool = True,
    limit: Optional[int] = None,
    per_class: int = 24,
) -> ClassificationData:
    """A deterministic synthetic resume->category dataset (no real person's data)."""
    import random

    rng = random.Random(cfg.seed)
    texts: List[str] = []
    label_strs: List[str] = []
    for cat, skills in _SYNTH_CATEGORIES.items():
        for i in range(per_class):
            picked = rng.sample(skills, k=min(6, len(skills)))
            extra = rng.sample(skills, k=min(3, len(skills)))
            body = rng.choice(_SYNTH_TEMPLATES).format(
                cat=cat, yrs=rng.randint(2, 12), skills=", ".join(picked),
                extra=", ".join(extra), edu=rng.choice(_SYNTH_EDU))
            txt = clean_text(body, max_chars=cfg.max_chars)
            if anonymize_text:
                txt = anonymize(txt)
            texts.append(txt)
            label_strs.append(cat)
    if limit:
        texts, label_strs = texts[:limit], label_strs[:limit]
    logger.info("Synthetic classification dataset: %d resumes across %d categories",
                len(texts), len(_SYNTH_CATEGORIES))
    return _finalize_classification(texts, label_strs, cfg)


def _finalize_classification(texts: List[str], label_strs: List[str], cfg: DataConfig) -> ClassificationData:
    """Build integer-labelled, stratified ClassificationData from (text, category) lists."""
    from datasets import ClassLabel, Dataset

    label2id, id2label = build_label_maps(label_strs)
    ds = Dataset.from_dict({"text": texts, "label": [label2id[s] for s in label_strs]})
    ds = ds.cast_column("label", ClassLabel(names=[id2label[i] for i in range(len(id2label))]))
    train, val, test = _stratified_split(ds, "label", (cfg.val_size, cfg.test_size), cfg.seed, cfg.stratify)
    return ClassificationData(train, val, test, label2id, id2label)


# ─────────────────────────────────────────────────────────────────────────────
# Matching dataset (resume <-> job description fit)
# ─────────────────────────────────────────────────────────────────────────────

def load_matching_dataset(cfg: DataConfig, anonymize_text: bool = True) -> MatchingData:
    """Load ``cnamuangtoun/resume-job-description-fit`` (3-class fit) with a val carve-out."""
    from datasets import ClassLabel, load_dataset

    logger.info("Loading matching dataset: %s", cfg.matching_dataset)
    raw = load_dataset(cfg.matching_dataset)
    train_raw = raw["train"]
    test_raw = raw["test"] if "test" in raw else None

    r_col, j_col, l_col = cfg.matching_resume_column, cfg.matching_jd_column, cfg.matching_label_column

    def _prep(ex):
        r = clean_text(ex[r_col], max_chars=cfg.max_chars)
        j = clean_text(ex[j_col], max_chars=cfg.max_chars)
        if anonymize_text:
            r = anonymize(r)
        return {"resume_text": r, "jd_text": j, "label_str": str(ex[l_col]).strip()}

    keep = ("resume_text", "jd_text", "label_str")
    train_raw = train_raw.map(_prep, remove_columns=[c for c in train_raw.column_names if c not in keep])
    label2id, id2label = build_label_maps(train_raw["label_str"])

    def _to_id(ds):
        ds = ds.map(lambda ex: {"label": label2id.get(ex["label_str"], 0)})
        ds = ds.cast_column("label", ClassLabel(names=[id2label[i] for i in range(len(id2label))]))
        return ds.remove_columns(["label_str"])

    train_full = _to_id(train_raw)
    # Carve a stratified validation set from train (dataset has no val split).
    split = train_full.train_test_split(test_size=0.1, seed=cfg.seed, stratify_by_column="label")
    train, val = split["train"], split["test"]

    if test_raw is not None:
        test_raw = test_raw.map(_prep, remove_columns=[c for c in test_raw.column_names if c not in keep])
        test = _to_id(test_raw)
    else:
        test = val

    logger.info(
        "Matching splits: train=%d val=%d test=%d | labels=%s",
        len(train), len(val), len(test), list(label2id),
    )
    return MatchingData(train, val, test, label2id, id2label)


__all__ = [
    "ClassificationData",
    "MatchingData",
    "load_classification_dataset",
    "load_matching_dataset",
    "build_label_maps",
    "compute_class_weights",
]

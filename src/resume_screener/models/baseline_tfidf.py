"""TF-IDF + Logistic Regression baseline classifier.

This is the *mandatory floor* the assignment asks for: a simple, fast, highly
maintainable classifier that the transformer must beat to justify its cost.
It also doubles as the CPU-friendly fallback in the agent/API when no fine-tuned
transformer is present, so the demo always runs.

Design notes
------------
* Word (1–2 gram) + char (3–5 gram) features capture both vocabulary and
  morphology/typos — important for noisy resume text.
* ``class_weight="balanced"`` handles the long-tailed category distribution.
* ``sublinear_tf=True`` dampens very frequent terms.
* Fully picklable via joblib (no GPU, no HF download).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from ..logging_utils import get_logger

logger = get_logger(__name__)


@dataclass
class BaselinePrediction:
    category: str
    confidence: float
    topk: List[tuple]


class TfidfBaseline:
    """TF-IDF (word+char) → LogisticRegression one-vs-rest classifier."""

    def __init__(self, max_features: int = 50000, C: float = 5.0, seed: int = 42):
        self.max_features = max_features
        self.C = C
        self.seed = seed
        self.pipeline = None
        self.labels: List[str] = []

    # ---- training ----------------------------------------------------------
    def build(self):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import FeatureUnion, Pipeline

        word_vec = TfidfVectorizer(
            sublinear_tf=True, ngram_range=(1, 2), min_df=2,
            max_features=self.max_features, strip_accents="unicode",
            analyzer="word", stop_words="english",
        )
        char_vec = TfidfVectorizer(
            sublinear_tf=True, ngram_range=(3, 5), min_df=2,
            max_features=self.max_features, analyzer="char_wb",
        )
        clf = LogisticRegression(
            C=self.C, max_iter=2000, class_weight="balanced",
            n_jobs=-1, random_state=self.seed,
        )
        return Pipeline([
            ("features", FeatureUnion([("word", word_vec), ("char", char_vec)])),
            ("clf", clf),
        ])

    def fit(self, texts: List[str], labels: List[str]) -> "TfidfBaseline":
        self.pipeline = self.build()
        logger.info("Fitting TF-IDF baseline on %d documents", len(texts))
        self.pipeline.fit(texts, labels)
        self.labels = list(self.pipeline.named_steps["clf"].classes_)
        return self

    # ---- inference ---------------------------------------------------------
    def predict(self, texts: List[str]) -> List[str]:
        self._check()
        return list(self.pipeline.predict(texts))

    def predict_proba(self, texts: List[str]):
        self._check()
        return self.pipeline.predict_proba(texts)

    def predict_one(self, text: str, k: int = 5) -> BaselinePrediction:
        import numpy as np

        proba = self.predict_proba([text])[0]
        order = np.argsort(proba)[::-1]
        topk = [(self.labels[i], float(proba[i])) for i in order[:k]]
        return BaselinePrediction(category=topk[0][0], confidence=topk[0][1], topk=topk)

    # ---- persistence -------------------------------------------------------
    def save(self, path: str | Path) -> Path:
        import joblib

        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"pipeline": self.pipeline, "labels": self.labels}, p)
        logger.info("Saved TF-IDF baseline -> %s", p)
        return p

    @classmethod
    def load(cls, path: str | Path) -> "TfidfBaseline":
        import joblib

        obj = cls()
        payload = joblib.load(path)
        obj.pipeline = payload["pipeline"]
        obj.labels = payload["labels"]
        return obj

    def _check(self):
        if self.pipeline is None:
            raise RuntimeError("TfidfBaseline is not fitted/loaded yet.")


__all__ = ["TfidfBaseline", "BaselinePrediction"]

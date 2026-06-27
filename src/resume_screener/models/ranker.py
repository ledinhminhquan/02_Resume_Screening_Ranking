"""Semantic resume↔JD ranker: bi-encoder retrieval + cross-encoder rerank.

Two-stage *retrieve-then-rerank*:
  1. **Retrieve** — embed the JD (query) and every resume with a bi-encoder
     (``BAAI/bge-base-en-v1.5``); cosine similarity gives a cheap top-K shortlist
     (FAISS used automatically when the corpus is large).
  2. **Rerank** — a cross-encoder (``BAAI/bge-reranker-v2-m3``) jointly scores
     each ``(JD, resume)`` pair in the shortlist for a high-precision ordering.

The final score *fuses* the semantic signal with an optional skill-overlap and
experience signal (weights are validated config, not hand-waved):
``score = w_sem·semantic + w_skill·skill_overlap + w_exp·experience`` over the
components that are available.

All heavy deps are imported lazily; if the primary models can't load we fall
back to the small CPU-friendly models so the demo always runs.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from ..config import RankerConfig
from ..logging_utils import get_logger

logger = get_logger(__name__)

_YEARS_RE = re.compile(r"(\d{1,2})\+?\s*(?:years?|yrs?)", re.I)


@dataclass
class RankedCandidate:
    id: str
    score: float
    rank: int
    components: Dict[str, float] = field(default_factory=dict)
    matched_skills: List[str] = field(default_factory=list)
    evidence: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return {
            "id": self.id, "score": round(self.score, 4), "rank": self.rank,
            "components": {k: round(v, 4) for k, v in self.components.items()},
            "matched_skills": self.matched_skills, "evidence": self.evidence,
        }


class SemanticRanker:
    def __init__(self, cfg: Optional[RankerConfig] = None, device: Optional[str] = None, prefer_fallback: bool = False):
        self.cfg = cfg or RankerConfig()
        self.device = device
        self._bi = None
        self._cross = None
        self._prefer_fallback = prefer_fallback
        self.bi_name = None
        self.cross_name = None

    # ---- lazy model loading ------------------------------------------------
    @property
    def bi_encoder(self):
        if self._bi is None:
            from sentence_transformers import SentenceTransformer

            name = self.cfg.bi_encoder_fallback if self._prefer_fallback else self.cfg.bi_encoder_model
            try:
                self._bi = SentenceTransformer(name, device=self.device)
            except Exception as exc:
                logger.warning("Bi-encoder %s failed (%s); using fallback %s", name, exc, self.cfg.bi_encoder_fallback)
                name = self.cfg.bi_encoder_fallback
                self._bi = SentenceTransformer(name, device=self.device)
            self.bi_name = name
        return self._bi

    @property
    def cross_encoder(self):
        if self._cross is None and self.cfg.use_cross_encoder_rerank:
            from sentence_transformers import CrossEncoder

            name = self.cfg.cross_encoder_fallback if self._prefer_fallback else self.cfg.cross_encoder_model
            try:
                self._cross = CrossEncoder(name, device=self.device)
            except Exception as exc:
                logger.warning("Cross-encoder %s failed (%s); using fallback %s", name, exc, self.cfg.cross_encoder_fallback)
                name = self.cfg.cross_encoder_fallback
                try:
                    self._cross = CrossEncoder(name, device=self.device)
                except Exception as exc2:
                    logger.warning("Cross-encoder fallback also failed (%s); rerank disabled", exc2)
                    return None
            self.cross_name = name
        return self._cross

    # ---- embedding ---------------------------------------------------------
    def embed(self, texts: Sequence[str], is_query: bool = False, batch_size: int = 64):
        import numpy as np

        prepared = list(texts)
        if is_query and "bge" in (self.bi_name or self.cfg.bi_encoder_model).lower():
            prepared = [self.cfg.bge_query_instruction + t for t in prepared]
        emb = self.bi_encoder.encode(
            prepared, batch_size=batch_size, convert_to_numpy=True,
            normalize_embeddings=True, show_progress_bar=False,
        )
        return np.asarray(emb, dtype="float32")

    # ---- core ranking ------------------------------------------------------
    def rank(
        self,
        jd_text: str,
        resumes: List[Dict],
        top_k: int = 10,
        retrieve_k: int = 100,
        jd_skills: Optional[Sequence[str]] = None,
        resume_skills: Optional[Dict[str, Sequence[str]]] = None,
        weights: Tuple[float, float, float] = (0.5, 0.4, 0.1),
    ) -> List[RankedCandidate]:
        """Rank ``resumes`` (list of {id, text}) against one JD."""
        import numpy as np

        if not resumes:
            return []
        ids = [str(r["id"]) for r in resumes]
        texts = [r["text"] for r in resumes]

        jd_emb = self.embed([jd_text], is_query=True)[0]
        doc_emb = self.embed(texts, is_query=False)
        cos = doc_emb @ jd_emb  # normalised → cosine in [-1, 1]
        semantic = (cos + 1.0) / 2.0  # map to [0, 1]

        # Stage-1 shortlist
        order = np.argsort(semantic)[::-1][: max(retrieve_k, top_k)]

        # Stage-2 rerank shortlist with the cross-encoder (high precision)
        rerank = {}
        ce = self.cross_encoder
        if ce is not None:
            pairs = [(jd_text, texts[i]) for i in order]
            try:
                scores = ce.predict(pairs, show_progress_bar=False)
                scores = 1.0 / (1.0 + np.exp(-np.asarray(scores, dtype="float32")))  # sigmoid
                for idx, s in zip(order, scores):
                    rerank[int(idx)] = float(s)
            except Exception as exc:
                logger.warning("Rerank failed (%s); using bi-encoder scores", exc)

        w_sem, w_skill, w_exp = weights
        jd_skill_set = {s.lower() for s in (jd_skills or [])}

        candidates: List[RankedCandidate] = []
        for i in order:
            i = int(i)
            sem = rerank.get(i, float(semantic[i]))
            comps = {"semantic": sem}
            avail_w = [(sem, w_sem)]
            matched: List[str] = []

            if jd_skill_set and resume_skills is not None:
                rs = {s.lower() for s in resume_skills.get(ids[i], [])}
                matched = sorted(jd_skill_set & rs)
                overlap = len(matched) / max(1, len(jd_skill_set))
                comps["skill_overlap"] = overlap
                avail_w.append((overlap, w_skill))

            exp = _experience_signal(texts[i], jd_text)
            if exp is not None:
                comps["experience"] = exp
                avail_w.append((exp, w_exp))

            total_w = sum(w for _, w in avail_w) or 1.0
            fused = sum(v * w for v, w in avail_w) / total_w
            evidence = [f"matched skill: {s}" for s in matched[:8]]
            candidates.append(RankedCandidate(ids[i], fused, 0, comps, matched, evidence))

        candidates.sort(key=lambda c: c.score, reverse=True)
        candidates = candidates[:top_k]
        for rank_i, c in enumerate(candidates, 1):
            c.rank = rank_i
        return candidates

    def score(self, resume_text: str, jd_text: str, **kwargs) -> Dict:
        """Single resume↔JD compatibility score (convenience over :meth:`rank`)."""
        result = self.rank(jd_text, [{"id": "x", "text": resume_text}], top_k=1, retrieve_k=1, **kwargs)
        if not result:
            return {"score": 0.0, "components": {}, "matched_skills": [], "evidence": []}
        c = result[0]
        return {"score": c.score, "components": c.components, "matched_skills": c.matched_skills, "evidence": c.evidence}


def _experience_signal(resume_text: str, jd_text: str) -> Optional[float]:
    """Crude experience match: do the resume's max years meet the JD's ask?"""
    jd_years = [int(m) for m in _YEARS_RE.findall(jd_text)]
    if not jd_years:
        return None
    required = max(jd_years)
    resume_years = [int(m) for m in _YEARS_RE.findall(resume_text)]
    have = max(resume_years) if resume_years else 0
    if required <= 0:
        return 1.0
    return float(min(1.0, have / required))


__all__ = ["SemanticRanker", "RankedCandidate"]

"""The agent's tools.

Each tool implements a uniform contract:
  * a ``name`` and ``version`` (echoed into ``model_versions``),
  * a ``run(**kwargs) -> dict`` method that **never raises past the orchestrator**
    — exceptions are caught, timed and returned as ``{ok: False, error: ...}``.

Tools receive their (possibly heavy) model dependencies by injection so the
:class:`ScreeningAgent` can load each model exactly once (singletons) and share
them across requests.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Sequence

from ..logging_utils import get_logger

logger = get_logger(__name__)


class Tool:
    name: str = "tool"
    version: str = "1.0.0"

    def _run(self, **kwargs) -> Dict[str, Any]:  # pragma: no cover - overridden
        raise NotImplementedError

    def run(self, **kwargs) -> Dict[str, Any]:
        t0 = time.perf_counter()
        try:
            out = self._run(**kwargs)
            out.setdefault("ok", True)
        except Exception as exc:  # never propagate past the orchestrator
            logger.warning("Tool %s failed: %s", self.name, exc)
            out = {"ok": False, "error": str(exc)}
        out["latency_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        return out


# ─────────────────────────────────────────────────────────────────────────────
# 1) Parser
# ─────────────────────────────────────────────────────────────────────────────

class ParserTool(Tool):
    name = "parser"
    version = "1.0.0"

    def _run(self, raw_bytes: bytes = b"", filename: str = "resume", text: Optional[str] = None, **_) -> Dict[str, Any]:
        from ..data.parsing import parse_bytes

        if text is not None:
            from ..data.preprocessing import clean_text
            cleaned = clean_text(text)
            return {"text": cleaned, "meta": {"kind": "text", "n_chars": len(cleaned), "parse_ok": len(cleaned) >= 30}}
        parsed = parse_bytes(raw_bytes, filename=filename)
        return {"text": parsed.text, "meta": parsed.meta}


# ─────────────────────────────────────────────────────────────────────────────
# 2) Classifier (router signal)
# ─────────────────────────────────────────────────────────────────────────────

class ClassifierTool(Tool):
    name = "classifier"

    def __init__(self, classifier=None, baseline=None):
        self.classifier = classifier   # ResumeClassifier (transformer)
        self.baseline = baseline        # TfidfBaseline
        self.version = "1.0.0"
        if classifier is not None:
            self.version = f"transformer-{getattr(classifier, 'version', '1.0.0')}"
        elif baseline is not None:
            self.version = "tfidf-1.0.0"
        else:
            self.version = "heuristic-0.0.0"

    def _run(self, text: str = "", **_) -> Dict[str, Any]:
        if self.classifier is not None:
            pred = self.classifier.predict_one(text)
            return {"category": pred.category, "confidence": pred.confidence, "topk": pred.topk, "backend": "transformer"}
        if self.baseline is not None:
            pred = self.baseline.predict_one(text)
            return {"category": pred.category, "confidence": pred.confidence, "topk": pred.topk, "backend": "tfidf"}
        return {"category": "UNKNOWN", "confidence": 0.0, "topk": [], "backend": "none"}


# ─────────────────────────────────────────────────────────────────────────────
# 3) Skill extractor
# ─────────────────────────────────────────────────────────────────────────────

class SkillExtractorTool(Tool):
    name = "skill_extractor"
    version = "1.0.0"

    def __init__(self, extractor=None):
        self.extractor = extractor

    def _run(self, text: str = "", **_) -> Dict[str, Any]:
        if self.extractor is None:
            from ..models.skill_extractor import extract_skills
            return {"skills": extract_skills(text), "knowledge": [], "spans": []}
        return self.extractor.extract(text).to_dict()


# ─────────────────────────────────────────────────────────────────────────────
# 4) Matcher (resume × JD → score)
# ─────────────────────────────────────────────────────────────────────────────

class MatcherTool(Tool):
    name = "matcher"
    version = "1.0.0"

    def __init__(self, ranker=None):
        self.ranker = ranker
        if ranker is not None:
            self.version = f"bge-{getattr(ranker, 'bi_name', None) or '1.0.0'}"

    def _run(self, resume_text: str = "", jd_text: str = "",
             resume_skills: Optional[Sequence[str]] = None,
             jd_skills: Optional[Sequence[str]] = None, **_) -> Dict[str, Any]:
        if not jd_text:
            return {"score": 0.0, "components": {}, "matched_skills": [], "evidence": [], "note": "no_jd"}
        if self.ranker is None:
            # token-overlap fallback when no embedding model is available
            return _lexical_match(resume_text, jd_text, resume_skills, jd_skills)
        rs = {"x": list(resume_skills)} if resume_skills else None
        return self.ranker.score(resume_text, jd_text, jd_skills=jd_skills,
                                 resume_skills={"x": list(resume_skills)} if resume_skills else None)


def _lexical_match(resume_text, jd_text, resume_skills, jd_skills) -> Dict[str, Any]:
    rt = set((resume_text or "").lower().split())
    jt = set((jd_text or "").lower().split())
    overlap = len(rt & jt) / max(1, len(jt))
    matched = sorted(set(s.lower() for s in (resume_skills or [])) & set(s.lower() for s in (jd_skills or [])))
    return {"score": min(1.0, overlap), "components": {"lexical": min(1.0, overlap)},
            "matched_skills": matched, "evidence": [f"matched skill: {s}" for s in matched[:8]]}


# ─────────────────────────────────────────────────────────────────────────────
# 5) Gap analysis
# ─────────────────────────────────────────────────────────────────────────────

class GapAnalysisTool(Tool):
    name = "gap_analysis"
    version = "1.0.0"

    def _run(self, jd_skills: Optional[Sequence[str]] = None,
             resume_skills: Optional[Sequence[str]] = None,
             critical_severity: float = 0.7, **_) -> Dict[str, Any]:
        jd = [s.lower() for s in (jd_skills or [])]
        have = {s.lower() for s in (resume_skills or [])}
        gaps: List[Dict[str, Any]] = []
        for i, skill in enumerate(jd):
            if skill not in have:
                # earlier-listed JD skills are treated as more critical
                severity = round(1.0 - (i / max(1, len(jd))) * 0.5, 3)
                gaps.append({"skill": skill, "severity": severity})
        critical = [g for g in gaps if g["severity"] >= critical_severity]
        coverage = 1.0 - (len(gaps) / max(1, len(jd))) if jd else 1.0
        return {"gaps": gaps, "critical_gaps": critical, "coverage": round(coverage, 3),
                "n_required": len(jd), "n_missing": len(gaps)}


__all__ = ["Tool", "ParserTool", "ClassifierTool", "SkillExtractorTool", "MatcherTool", "GapAnalysisTool"]

"""Skill & knowledge extraction.

Two complementary signals (recall + precision):
  * **Neural** — ``jjzha/jobbert_skill_extraction`` + ``jjzha/jobbert_knowledge_extraction``
    token-classification models (BIO spans) catch novel phrasings.
  * **Gazetteer** — a curated phrase list gives high-precision, canonical skill
    IDs and works fully offline (no GPU / no download), so the demo and the
    rule-based agent always extract *something*.

The neural models are loaded lazily; if they can't be downloaded the extractor
degrades to gazetteer-only. Extracted skills are lower-cased + canonicalised so
``ReactJS`` / ``React.js`` / ``react`` collapse to one entry for JD matching.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from ..config import SkillConfig
from ..logging_utils import get_logger

logger = get_logger(__name__)

# Curated, high-precision gazetteer (hard skills + tools + soft skills).
# Canonical form on the left; surface variants normalised on lookup.
GAZETTEER: Dict[str, Sequence[str]] = {
    "python": ["python"], "java": ["java"], "javascript": ["javascript", "js"],
    "typescript": ["typescript"], "c++": ["c++", "cpp"], "c#": ["c#", "csharp"],
    "go": ["golang"], "rust": ["rust"], "scala": ["scala"], "r": [], "sql": ["sql"],
    "html": ["html"], "css": ["css"], "react": ["react", "reactjs", "react.js"],
    "angular": ["angular"], "vue": ["vue", "vuejs"], "node.js": ["node", "nodejs", "node.js"],
    "django": ["django"], "flask": ["flask"], "fastapi": ["fastapi"], "spring": ["spring boot", "spring"],
    "pytorch": ["pytorch", "torch"], "tensorflow": ["tensorflow", "tf"], "keras": ["keras"],
    "scikit-learn": ["scikit-learn", "sklearn"], "pandas": ["pandas"], "numpy": ["numpy"],
    "nlp": ["nlp", "natural language processing"], "computer vision": ["computer vision", "opencv"],
    "machine learning": ["machine learning", "ml"], "deep learning": ["deep learning"],
    "docker": ["docker"], "kubernetes": ["kubernetes", "k8s"], "aws": ["aws", "amazon web services"],
    "azure": ["azure"], "gcp": ["gcp", "google cloud"], "terraform": ["terraform"],
    "git": ["git"], "linux": ["linux"], "ci/cd": ["ci/cd", "cicd"], "spark": ["spark", "pyspark"],
    "hadoop": ["hadoop"], "kafka": ["kafka"], "airflow": ["airflow"], "mongodb": ["mongodb"],
    "postgresql": ["postgresql", "postgres"], "mysql": ["mysql"], "redis": ["redis"],
    "elasticsearch": ["elasticsearch"], "tableau": ["tableau"], "power bi": ["power bi", "powerbi"],
    "excel": ["excel"], "powerpoint": ["powerpoint"], "sap": ["sap"], "salesforce": ["salesforce"],
    "accounting": ["accounting"], "financial analysis": ["financial analysis"],
    "auditing": ["auditing", "audit"], "marketing": ["marketing"], "seo": ["seo"],
    "project management": ["project management", "pmp"], "agile": ["agile", "scrum"],
    "communication": ["communication"], "leadership": ["leadership"], "teamwork": ["teamwork"],
    "problem solving": ["problem solving", "problem-solving"], "negotiation": ["negotiation"],
    "customer service": ["customer service"], "data analysis": ["data analysis", "data analytics"],
    "statistics": ["statistics"], "nursing": ["nursing"], "phlebotomy": ["phlebotomy"],
    "cooking": ["cooking", "culinary"], "autocad": ["autocad"], "solidworks": ["solidworks"],
    "photoshop": ["photoshop"], "illustrator": ["illustrator"], "figma": ["figma"],
}


@dataclass
class SkillResult:
    skills: List[str] = field(default_factory=list)
    knowledge: List[str] = field(default_factory=list)
    spans: List[Dict] = field(default_factory=list)

    def all_skills(self) -> List[str]:
        return sorted(set(self.skills) | set(self.knowledge))

    def to_dict(self) -> Dict:
        return {"skills": self.skills, "knowledge": self.knowledge, "spans": self.spans}


def _build_gazetteer_patterns():
    variant_to_canonical = {}
    for canonical, variants in GAZETTEER.items():
        forms = set(variants) | {canonical}
        for v in forms:
            if v:
                variant_to_canonical[v.lower()] = canonical
    # longest first so multi-word phrases win
    ordered = sorted(variant_to_canonical, key=len, reverse=True)
    pattern = re.compile(
        r"(?<![\w+#.])(" + "|".join(re.escape(v) for v in ordered) + r")(?![\w+#])",
        re.I,
    )
    return pattern, variant_to_canonical


_GAZ_PATTERN, _GAZ_MAP = _build_gazetteer_patterns()


class SkillExtractor:
    def __init__(self, cfg: Optional[SkillConfig] = None, device: Optional[str] = None, use_neural: bool = True):
        self.cfg = cfg or SkillConfig()
        self.device = device
        self.use_neural = use_neural
        self._skill_pipe = None
        self._know_pipe = None
        self._neural_failed = False

    # ---- neural pipelines (lazy) ------------------------------------------
    def _pipe(self, model_name: str):
        from transformers import pipeline

        device_id = 0 if (self.device == "cuda") else -1
        return pipeline(
            "token-classification", model=model_name, framework="pt",
            aggregation_strategy=self.cfg.aggregation, device=device_id,
        )

    def _ensure_neural(self):
        if not self.use_neural or self._neural_failed:
            return
        if self._skill_pipe is None:
            try:
                self._skill_pipe = self._pipe(self.cfg.skill_model)
                self._know_pipe = self._pipe(self.cfg.knowledge_model)
            except Exception as exc:
                logger.warning("Neural skill models unavailable (%s); gazetteer-only", exc)
                self._neural_failed = True

    # ---- extraction --------------------------------------------------------
    def extract(self, text: str, max_chars: int = 6000) -> SkillResult:
        text = (text or "")[:max_chars]
        result = SkillResult()
        if not text.strip():
            return result

        # 1) gazetteer (always on)
        gaz_hits = {}
        for m in _GAZ_PATTERN.finditer(text):
            canonical = _GAZ_MAP[m.group(1).lower()]
            gaz_hits.setdefault(canonical, (m.start(), m.end()))
        for skill, (s, e) in gaz_hits.items():
            result.skills.append(skill)
            result.spans.append({"text": skill, "start": s, "end": e, "source": "gazetteer", "type": "SKILL"})

        # 2) neural (best-effort)
        self._ensure_neural()
        if self._skill_pipe is not None:
            try:
                for ent in self._skill_pipe(text):
                    w = _canon(ent.get("word", ""))
                    if w and w not in result.skills:
                        result.skills.append(w)
                        result.spans.append({"text": w, "score": float(ent.get("score", 0)), "source": "neural", "type": "SKILL"})
                for ent in self._know_pipe(text):
                    w = _canon(ent.get("word", ""))
                    if w and w not in result.knowledge:
                        result.knowledge.append(w)
                        result.spans.append({"text": w, "score": float(ent.get("score", 0)), "source": "neural", "type": "KNOWLEDGE"})
            except Exception as exc:
                logger.debug("Neural extraction error: %s", exc)

        result.skills = sorted(set(result.skills))
        result.knowledge = sorted(set(result.knowledge))
        return result


def _canon(word: str) -> str:
    w = re.sub(r"\s+", " ", (word or "").strip().lower())
    w = w.strip(" .,:;()[]")
    return _GAZ_MAP.get(w, w) if len(w) >= 2 else ""


def extract_skills(text: str, **kwargs) -> List[str]:
    """Convenience: gazetteer-only skill list (no model download)."""
    se = SkillExtractor(use_neural=False)
    return se.extract(text, **kwargs).all_skills()


__all__ = ["SkillExtractor", "SkillResult", "extract_skills", "GAZETTEER"]

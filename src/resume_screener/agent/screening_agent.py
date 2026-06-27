"""The agentic screening pipeline.

``ScreeningAgent`` wires the five tools and the chosen orchestrator (rule | LLM)
into the spine:

    parse → classify → route → extract skills → match vs JD → gap analysis →
    decide → (clarify?) → return AgentState

Models are loaded once (singletons) with graceful fallback at every layer, so
the agent runs end-to-end on a clean machine (CPU-only, no fine-tuned model)
using the TF-IDF baseline + gazetteer + small sentence-transformer — and
transparently upgrades to the fine-tuned transformer + BGE models when present.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

from ..config import AppConfig
from ..logging_utils import JsonlLogger, get_logger
from .policy import route_weights
from .state import Action, AgentState, ToolTrace
from .tools import (ClassifierTool, GapAnalysisTool, MatcherTool, ParserTool, SkillExtractorTool)
from .llm_orchestrator import make_orchestrator

logger = get_logger(__name__)


class ScreeningAgent:
    def __init__(self, cfg: Optional[AppConfig] = None, *, load_transformer: bool = True,
                 load_ranker: bool = True, load_skills_model: bool = True):
        self.cfg = cfg or AppConfig()
        self.orchestrator = make_orchestrator(self.cfg.agent)

        classifier, baseline = self._load_classifier(load_transformer)
        ranker = self._load_ranker(load_ranker)
        skills = self._load_skill_extractor(load_skills_model)

        self.parser = ParserTool()
        self.classifier_tool = ClassifierTool(classifier=classifier, baseline=baseline)
        self.skill_tool = SkillExtractorTool(extractor=skills)
        self.matcher = MatcherTool(ranker=ranker)
        self.gap_tool = GapAnalysisTool()
        self.ranker = ranker

        self._pred_logger = None
        if self.cfg.serving.log_predictions:
            self._pred_logger = JsonlLogger(self.cfg.serving.prediction_log_path)

    # ---- model loading with graceful fallback ------------------------------
    def _load_classifier(self, load_transformer: bool):
        classifier = baseline = None
        if load_transformer:
            try:
                from ..models.classifier import ResumeClassifier
                classifier = ResumeClassifier.from_config(self.cfg.classifier)
                logger.info("Loaded fine-tuned classifier (v%s)", classifier.version)
            except Exception as exc:
                logger.info("No fine-tuned classifier (%s); trying TF-IDF baseline.", exc)
        if classifier is None:
            try:
                from ..models.baseline_tfidf import TfidfBaseline
                from ..config import model_dir
                path = Path(model_dir()) / "baselines" / "tfidf_logreg.joblib"
                if path.exists():
                    baseline = TfidfBaseline.load(path)
                    logger.info("Loaded TF-IDF baseline classifier.")
            except Exception as exc:
                logger.info("No baseline classifier available (%s).", exc)
        return classifier, baseline

    def _load_ranker(self, load_ranker: bool):
        if not load_ranker:
            return None
        import importlib.util
        if importlib.util.find_spec("sentence_transformers") is None:
            logger.info("sentence-transformers not installed; matcher will use lexical fallback.")
            return None
        try:
            from ..models.ranker import SemanticRanker
            return SemanticRanker(self.cfg.ranker)
        except Exception as exc:
            logger.warning("Ranker unavailable (%s); matcher will use lexical fallback.", exc)
            return None

    def _load_skill_extractor(self, load_skills_model: bool):
        try:
            from ..models.skill_extractor import SkillExtractor
            return SkillExtractor(self.cfg.skills, use_neural=load_skills_model)
        except Exception as exc:
            logger.warning("Skill extractor init failed (%s); using gazetteer-only tool.", exc)
            return None

    # ---- helpers -----------------------------------------------------------
    def _trace(self, state: AgentState, tool, out: Dict, summary: str) -> None:
        state.add_trace(ToolTrace(
            tool=tool.name, ok=out.get("ok", True),
            latency_ms=out.get("latency_ms", 0.0), summary=summary,
            error=out.get("error"),
        ))
        ver = getattr(tool, "version", "1.0.0")
        if out.get("ok", True):
            state.model_versions[tool.name] = ver

    def _confidence(self, state: AgentState) -> float:
        conf = state.category_conf or 0.0
        if not state.jd_text:
            return round(conf, 3)
        s, cfg = state.match_score, self.cfg.agent
        if s >= cfg.shortlist_threshold or s <= cfg.reject_threshold:
            decisive = 0.85
        else:  # inside the ambiguous band → less decisive
            band = max(1e-6, cfg.shortlist_threshold - cfg.reject_threshold)
            edge = min(s - cfg.reject_threshold, cfg.shortlist_threshold - s)
            decisive = 0.2 + 0.4 * (1 - edge / (band / 2))
        return round(min(1.0, 0.4 * conf + 0.6 * decisive), 3)

    # ---- main entrypoint ---------------------------------------------------
    def screen(self, *, raw_bytes: Optional[bytes] = None, text: Optional[str] = None,
               filename: str = "resume", jd_text: Optional[str] = None,
               resume_id: str = "candidate", bias_blind: bool = False) -> AgentState:
        state = AgentState(resume_id=resume_id, jd_text=jd_text, filename=filename)

        # 1) PARSE
        out = self.parser.run(raw_bytes=raw_bytes or b"", filename=filename, text=text)
        state.text = out.get("text", "")
        state.parse_meta = out.get("meta", {})
        self._trace(state, self.parser, out, f"parsed {state.parse_meta.get('n_chars', 0)} chars")
        if not state.parse_meta.get("parse_ok", False):
            state.action, state.rationale = self.orchestrator.decide(state, self.cfg.agent)
            state.clarifying_questions = self.orchestrator.questions(state, self.cfg.agent)
            return self._finish(state)

        score_text = state.text
        if bias_blind:
            from ..data.parsing import bias_blind as _bb
            score_text = _bb(state.text)

        # 2) CLASSIFY (router signal)
        out = self.classifier_tool.run(text=score_text)
        state.category = out.get("category")
        state.category_conf = out.get("confidence", 0.0)
        state.category_topk = out.get("topk", [])
        self._trace(state, self.classifier_tool, out, f"category={state.category} ({state.category_conf:.2f})")

        # 3) ROUTE (decision point 1)
        state.route = self.orchestrator.route(state, self.cfg.agent)

        # 4) EXTRACT skills (resume + JD)
        out = self.skill_tool.run(text=score_text)
        state.skills = out.get("skills", [])
        self._trace(state, self.skill_tool, out, f"{len(state.skills)} skills")
        if jd_text:
            jout = self.skill_tool.run(text=jd_text)
            state.jd_skills = jout.get("skills", [])

        # 5) MATCH vs JD
        if jd_text:
            weights = route_weights(state.route)
            out = self.matcher.run(
                resume_text=score_text, jd_text=jd_text,
                resume_skills=state.skills, jd_skills=state.jd_skills,
            )
            state.match_score = out.get("score", 0.0)
            state.match_components = out.get("components", {})
            state.match_evidence = out.get("evidence", [])
            self._trace(state, self.matcher, out, f"match={state.match_score:.2f} route={state.route}")

            # 6) GAP analysis
            gout = self.gap_tool.run(jd_skills=state.jd_skills, resume_skills=state.skills,
                                     critical_severity=self.cfg.agent.critical_gap_severity)
            state.gaps = gout.get("gaps", [])
            self._trace(state, self.gap_tool, gout, f"{gout.get('n_missing', 0)}/{gout.get('n_required', 0)} gaps")

        # 7) CONFIDENCE + DECIDE (decision point 2)
        state.overall_confidence = self._confidence(state)
        state.action, state.rationale = self.orchestrator.decide(state, self.cfg.agent)

        # 8) CLARIFY (decision point 3)
        if state.action == Action.CLARIFY:
            state.clarifying_questions = self.orchestrator.questions(state, self.cfg.agent)

        return self._finish(state)

    def _finish(self, state: AgentState) -> AgentState:
        state.model_versions["orchestrator"] = self.orchestrator.name
        if self._pred_logger is not None:
            try:
                self._pred_logger.log(
                    "screen", resume_id=state.resume_id, action=str(state.action),
                    category=state.category, category_conf=state.category_conf,
                    match_score=state.match_score, overall_confidence=state.overall_confidence,
                    route=state.route, n_gaps=len(state.gaps),
                )
            except Exception as exc:  # logging must never break a response
                logger.debug("prediction log failed: %s", exc)
        return state

    # ---- batch ranking (N resumes vs one JD) -------------------------------
    def rank(self, jd_text: str, resumes: List[Dict], top_k: int = 10) -> Dict:
        """Rank many resumes against one JD (the /match endpoint)."""
        jd_skills = self.skill_tool.run(text=jd_text).get("skills", [])
        resume_skill_map: Dict[str, List[str]] = {}
        prepared = []
        for r in resumes:
            rid = str(r["id"])
            rtext = r.get("text", "")
            resume_skill_map[rid] = self.skill_tool.run(text=rtext).get("skills", [])
            prepared.append({"id": rid, "text": rtext})

        if self.ranker is not None:
            ranked = self.ranker.rank(jd_text, prepared, top_k=top_k,
                                      jd_skills=jd_skills, resume_skills=resume_skill_map)
            ranking = [c.to_dict() for c in ranked]
        else:  # lexical fallback
            scored = []
            for r in prepared:
                out = self.matcher.run(resume_text=r["text"], jd_text=jd_text,
                                       resume_skills=resume_skill_map[r["id"]], jd_skills=jd_skills)
                scored.append({"id": r["id"], "score": out.get("score", 0.0),
                               "components": out.get("components", {}),
                               "matched_skills": out.get("matched_skills", []), "evidence": out.get("evidence", [])})
            scored.sort(key=lambda x: x["score"], reverse=True)
            ranking = [{**s, "rank": i + 1} for i, s in enumerate(scored[:top_k])]

        return {"jd_skills_required": jd_skills, "ranking": ranking,
                "model_versions": {"matcher": self.matcher.version, "skill_extractor": self.skill_tool.version}}


# Module-level singleton for the API.
_AGENT: Optional[ScreeningAgent] = None


def get_agent(cfg: Optional[AppConfig] = None, **kwargs) -> ScreeningAgent:
    global _AGENT
    if _AGENT is None:
        _AGENT = ScreeningAgent(cfg, **kwargs)
    return _AGENT


__all__ = ["ScreeningAgent", "get_agent"]

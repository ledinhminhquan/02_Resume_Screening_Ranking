"""Two interchangeable agent "brains" with identical typed I/O.

* :class:`RuleOrchestrator` — deterministic, zero external dependencies, default.
* :class:`LLMOrchestrator` — optional Anthropic-backed brain for the three
  decision points (route / decide / questions). It **always validates** the
  model output and **falls back to the rule version** on any error, missing key,
  or malformed response. So enabling the LLM can only *enrich*, never break, the
  system.

Both expose the same three methods returning the same types, so the
:class:`ScreeningAgent` is agnostic to which brain is active.
"""

from __future__ import annotations

import json
import os
from typing import List, Tuple

from ..config import AgentConfig
from ..logging_utils import get_logger
from .policy import RulePolicy, rule_questions, rule_route
from .state import Action, AgentState

logger = get_logger(__name__)


class RuleOrchestrator:
    name = "rule"

    def route(self, state: AgentState, cfg: AgentConfig) -> str:
        return rule_route(state.category or "", state.category_conf, cfg)

    def decide(self, state: AgentState, cfg: AgentConfig) -> Tuple[Action, str]:
        return RulePolicy.decide(state, cfg)

    def questions(self, state: AgentState, cfg: AgentConfig) -> List[str]:
        return rule_questions(state, cfg)


class LLMOrchestrator(RuleOrchestrator):
    """Anthropic-backed brain; inherits rule methods as the fallback path."""

    name = "llm"

    def __init__(self, cfg: AgentConfig):
        self.cfg = cfg
        self._client = None
        self._enabled = True
        api_key = os.environ.get(cfg.llm_api_key_env)
        if not api_key:
            logger.info("No LLM API key in $%s; LLMOrchestrator will use rule fallback.", cfg.llm_api_key_env)
            self._enabled = False
        else:
            try:
                import anthropic  # type: ignore

                self._client = anthropic.Anthropic(api_key=api_key)
            except Exception as exc:
                logger.warning("anthropic SDK unavailable (%s); using rule fallback.", exc)
                self._enabled = False

    # ---- helpers -----------------------------------------------------------
    def _call(self, system: str, user: str) -> str:
        resp = self._client.messages.create(
            model=self.cfg.llm_model,
            max_tokens=self.cfg.llm_max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        return "".join(block.text for block in resp.content if getattr(block, "type", "") == "text")

    @staticmethod
    def _summary(state: AgentState) -> str:
        return json.dumps({
            "category": state.category, "category_conf": round(state.category_conf, 3),
            "match_score": round(state.match_score, 3), "components": state.match_components,
            "overall_confidence": round(state.overall_confidence, 3),
            "gaps": state.gaps[:8], "n_skills": len(state.skills),
            "has_jd": bool(state.jd_text),
        }, ensure_ascii=False)

    # ---- decision points ---------------------------------------------------
    def decide(self, state: AgentState, cfg: AgentConfig) -> Tuple[Action, str]:
        if not self._enabled:
            return super().decide(state, cfg)
        try:
            system = (
                "You are a fair, compliance-aware hiring assistant. You NEVER auto-reject "
                "on demographic proxies. Choose one action: shortlist, review, reject, "
                "needs_clarification. Respond as compact JSON {\"action\":..., \"rationale\":...}."
            )
            user = (
                f"Thresholds: shortlist>={cfg.shortlist_threshold}, reject<{cfg.reject_threshold}, "
                f"low_confidence<{cfg.low_confidence_threshold}.\nCandidate signals: {self._summary(state)}\n"
                "Decide the action and give a one-sentence evidence-based rationale."
            )
            raw = self._call(system, user)
            data = json.loads(raw[raw.find("{"): raw.rfind("}") + 1])
            action = Action(data["action"])
            return action, str(data.get("rationale", "")).strip() or "LLM decision."
        except Exception as exc:
            logger.warning("LLM decide failed (%s); rule fallback.", exc)
            return super().decide(state, cfg)

    def questions(self, state: AgentState, cfg: AgentConfig) -> List[str]:
        if not self._enabled:
            return super().questions(state, cfg)
        try:
            system = "You generate at most N short, specific clarifying questions for a recruiter. Output a JSON list of strings."
            user = f"N={cfg.max_clarifying_questions}. Signals: {self._summary(state)}. Top categories: {state.category_topk[:3]}."
            raw = self._call(system, user)
            data = json.loads(raw[raw.find("["): raw.rfind("]") + 1])
            qs = [str(q).strip() for q in data if str(q).strip()]
            return qs[: cfg.max_clarifying_questions] or super().questions(state, cfg)
        except Exception as exc:
            logger.warning("LLM questions failed (%s); rule fallback.", exc)
            return super().questions(state, cfg)


def make_orchestrator(cfg: AgentConfig):
    """Factory: return the configured brain (rule | llm)."""
    if cfg.orchestrator == "llm":
        return LLMOrchestrator(cfg)
    return RuleOrchestrator()


__all__ = ["RuleOrchestrator", "LLMOrchestrator", "make_orchestrator"]

"""Deterministic decision policy + routing + clarifying-question generation.

These are the three *decision points* that make the system agentic — each acts
on the model's own intermediate outputs:

  1. ``rule_route``      — pick a matching profile from (category, confidence).
  2. ``RulePolicy.decide`` — branch on (score, confidence, gap severity).
  3. ``rule_questions``  — generate targeted questions when the agent is unsure.

Thresholds come from :class:`~resume_screener.config.AgentConfig` so the policy
is *versioned configuration*, not magic numbers buried in code.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

from ..config import AgentConfig
from .state import Action, AgentState

# Category → matching-weight profile (semantic, skill_overlap, experience).
# Technical roles weight skills more; relationship roles weight semantics more.
ROUTE_PROFILES: Dict[str, Tuple[float, float, float]] = {
    "technical": (0.45, 0.45, 0.10),
    "business": (0.55, 0.30, 0.15),
    "creative": (0.60, 0.30, 0.10),
    "healthcare": (0.50, 0.40, 0.10),
    "default": (0.50, 0.40, 0.10),
}

_TECHNICAL = {"INFORMATION-TECHNOLOGY", "ENGINEERING", "AUTOMOBILE", "AVIATION", "CONSTRUCTION"}
_BUSINESS = {"BANKING", "FINANCE", "ACCOUNTANT", "SALES", "BUSINESS-DEVELOPMENT", "CONSULTANT", "HR", "BPO", "PUBLIC-RELATIONS"}
_CREATIVE = {"ARTS", "DESIGNER", "DIGITAL-MEDIA", "APPAREL"}
_HEALTHCARE = {"HEALTHCARE", "FITNESS"}


def rule_route(category: str, confidence: float, cfg: AgentConfig) -> str:
    """Decision point 1 — choose a matching profile from the classifier output."""
    if confidence < cfg.low_confidence_threshold:
        return "default"  # don't trust a weak category to skew weights
    cat = (category or "").upper()
    if cat in _TECHNICAL:
        return "technical"
    if cat in _BUSINESS:
        return "business"
    if cat in _CREATIVE:
        return "creative"
    if cat in _HEALTHCARE:
        return "healthcare"
    return "default"


def route_weights(route: str) -> Tuple[float, float, float]:
    return ROUTE_PROFILES.get(route, ROUTE_PROFILES["default"])


class RulePolicy:
    """Deterministic decision tree (human-in-the-loop, never auto-rejects blindly)."""

    @staticmethod
    def decide(state: AgentState, cfg: AgentConfig) -> Tuple[Action, str]:
        # Decision point 2 — branch on parse/confidence/score/gaps.
        if not state.text or not state.parse_meta.get("parse_ok", False):
            return Action.CLARIFY, "Resume could not be read reliably; ask the candidate to re-upload."

        if state.jd_text:
            critical = [g for g in state.gaps if g.get("severity", 0) >= cfg.critical_gap_severity]
            if state.overall_confidence < cfg.low_confidence_threshold:
                return Action.CLARIFY, (
                    f"Low overall confidence ({state.overall_confidence:.2f}); "
                    "clarifying questions needed before a decision."
                )
            if state.match_score >= cfg.shortlist_threshold and not critical:
                return Action.SHORTLIST, (
                    f"Strong match (score {state.match_score:.2f} ≥ {cfg.shortlist_threshold}) "
                    f"with no critical skill gaps."
                )
            if state.match_score < cfg.reject_threshold:
                return Action.REJECT, (
                    f"Weak match (score {state.match_score:.2f} < {cfg.reject_threshold}); "
                    "recommended not to advance (subject to human review)."
                )
            reason = "borderline match" if not critical else f"{len(critical)} critical skill gap(s)"
            return Action.REVIEW, f"Send to human review: {reason} (score {state.match_score:.2f})."

        # No JD provided → categorisation-only run.
        if state.category_conf < cfg.low_confidence_threshold:
            return Action.CLARIFY, "Resume category is ambiguous; ask for the target role."
        return Action.REVIEW, f"Categorised as {state.category} (conf {state.category_conf:.2f}); no JD to score against."


def rule_questions(state: AgentState, cfg: AgentConfig) -> List[str]:
    """Decision point 3 — targeted clarifying questions generated on uncertainty."""
    qs: List[str] = []
    if not state.text or not state.parse_meta.get("parse_ok", False):
        qs.append("The uploaded file could not be read. Could you re-upload a text-based PDF or DOCX?")
        return qs[: cfg.max_clarifying_questions]

    # ambiguous category (top-2 within a small margin)
    if len(state.category_topk) >= 2:
        (c1, p1), (c2, p2) = state.category_topk[0], state.category_topk[1]
        if p1 - p2 < 0.15:
            qs.append(f"Is this candidate primarily a {c1} or {c2} profile?")

    if state.category_conf < cfg.low_confidence_threshold:
        qs.append("What is the exact target role/title for this candidate?")

    critical = [g["skill"] for g in state.gaps if g.get("severity", 0) >= cfg.critical_gap_severity]
    for skill in critical[:2]:
        qs.append(f"The resume doesn't clearly show '{skill}'. Does the candidate have experience with it?")

    if not qs:
        qs.append("Could you confirm the must-have requirements for this role so the match can be tightened?")
    return qs[: cfg.max_clarifying_questions]


__all__ = ["rule_route", "route_weights", "RulePolicy", "rule_questions", "ROUTE_PROFILES"]

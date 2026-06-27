"""Agent state + audit primitives.

``AgentState`` is the single mutable object threaded through every step of the
screening pipeline. It is fully serialisable so it can be logged, replayed and
returned to the API caller as an **audit trail** — every tool call, latency and
intermediate decision is captured. This transparency is a core part of the
responsible-AI story (the agent never makes an opaque, un-citable decision).
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any, Dict, List, Optional


class Action(str, Enum):
    """Terminal decision the agent recommends for a candidate."""
    SHORTLIST = "shortlist"
    REVIEW = "review"               # human-in-the-loop
    REJECT = "reject"
    CLARIFY = "needs_clarification"


@dataclass
class ToolTrace:
    """One entry in the agent's audit log."""
    tool: str
    ok: bool
    latency_ms: float
    summary: str
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class AgentState:
    # --- inputs ---
    resume_id: str
    jd_text: Optional[str] = None
    filename: str = "resume"

    # --- intermediate (filled step by step) ---
    text: Optional[str] = None
    parse_meta: Dict[str, Any] = field(default_factory=dict)
    category: Optional[str] = None
    category_conf: float = 0.0
    category_topk: List[Any] = field(default_factory=list)
    route: str = "default"
    skills: List[str] = field(default_factory=list)
    jd_skills: List[str] = field(default_factory=list)
    match_score: float = 0.0
    match_components: Dict[str, float] = field(default_factory=dict)
    match_evidence: List[str] = field(default_factory=list)
    gaps: List[Dict[str, Any]] = field(default_factory=list)
    overall_confidence: float = 0.0

    # --- output ---
    action: Optional[Action] = None
    rationale: str = ""
    clarifying_questions: List[str] = field(default_factory=list)

    # --- audit ---
    trace: List[ToolTrace] = field(default_factory=list)
    model_versions: Dict[str, str] = field(default_factory=dict)

    def add_trace(self, trace: ToolTrace) -> None:
        self.trace.append(trace)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["action"] = self.action.value if isinstance(self.action, Action) else self.action
        d["trace"] = [t.to_dict() if isinstance(t, ToolTrace) else t for t in self.trace]
        return d


__all__ = ["Action", "ToolTrace", "AgentState"]

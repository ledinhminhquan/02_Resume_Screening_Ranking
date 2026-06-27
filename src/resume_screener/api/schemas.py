"""Pydantic request/response schemas for the REST API."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class ClassifyRequest(BaseModel):
    text: str = Field(..., description="Raw resume text to classify.")


class ClassifyResponse(BaseModel):
    category: str
    confidence: float
    topk: List[List[Any]] = Field(default_factory=list)
    backend: str = "unknown"
    latency_ms: float = 0.0
    model_versions: Dict[str, str] = Field(default_factory=dict)


class ParseResponse(BaseModel):
    text: str
    meta: Dict[str, Any] = Field(default_factory=dict)
    latency_ms: float = 0.0


class ResumeItem(BaseModel):
    id: str
    text: str


class MatchRequest(BaseModel):
    jd_text: str = Field(..., description="The job description to rank candidates against.")
    resumes: List[ResumeItem] = Field(..., description="Candidate resumes (id + text).")
    top_k: int = Field(10, ge=1, le=500)


class RankedItem(BaseModel):
    id: str
    score: float
    rank: int
    components: Dict[str, float] = Field(default_factory=dict)
    matched_skills: List[str] = Field(default_factory=list)
    evidence: List[str] = Field(default_factory=list)


class MatchResponse(BaseModel):
    jd_skills_required: List[str] = Field(default_factory=list)
    ranking: List[RankedItem] = Field(default_factory=list)
    model_versions: Dict[str, str] = Field(default_factory=dict)
    latency_ms: float = 0.0


class ScreenResponse(BaseModel):
    resume_id: str
    action: Optional[str]
    rationale: str = ""
    category: Optional[str] = None
    category_conf: float = 0.0
    route: str = "default"
    match_score: float = 0.0
    match_components: Dict[str, float] = Field(default_factory=dict)
    overall_confidence: float = 0.0
    skills: List[str] = Field(default_factory=list)
    jd_skills: List[str] = Field(default_factory=list)
    gaps: List[Dict[str, Any]] = Field(default_factory=list)
    clarifying_questions: List[str] = Field(default_factory=list)
    trace: List[Dict[str, Any]] = Field(default_factory=list)
    model_versions: Dict[str, str] = Field(default_factory=dict)


class HealthResponse(BaseModel):
    status: str = "ok"
    version: str = "1.0.0"
    models_loaded: Dict[str, bool] = Field(default_factory=dict)
    model_versions: Dict[str, str] = Field(default_factory=dict)


class BatchSubmitResponse(BaseModel):
    job_id: str
    status: str
    count: int


class BatchStatusResponse(BaseModel):
    job_id: str
    status: str
    done: int
    total: int
    result: Optional[List[Dict[str, Any]]] = None


class ErrorResponse(BaseModel):
    detail: str
    code: str = "ERROR"


__all__ = [
    "ClassifyRequest", "ClassifyResponse", "ParseResponse", "ResumeItem",
    "MatchRequest", "RankedItem", "MatchResponse", "ScreenResponse",
    "HealthResponse", "BatchSubmitResponse", "BatchStatusResponse", "ErrorResponse",
]

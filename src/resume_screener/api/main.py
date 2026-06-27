"""FastAPI service exposing the resume screening + ranking system.

Endpoints
---------
* ``GET  /health``   liveness/readiness + active model versions
* ``POST /parse``    file → normalised text + metadata
* ``POST /classify`` text → job category + confidence
* ``POST /match``    rank N resumes against one JD (batch)
* ``POST /screen``   full agentic pipeline for one resume (returns AgentState)
* ``POST /batch``    async screen many resumes (job id), ``GET /batch/{id}``
* ``GET  /metrics``  Prometheus metrics (if ``prometheus_client`` is installed)

Models are loaded once into a singleton agent at first use. Every response echoes
``model_versions`` for traceability.
"""

from __future__ import annotations

import time
import uuid
from typing import Dict, List

from ..logging_utils import get_logger
from .dependencies import get_config, get_screening_agent
from .schemas import (BatchStatusResponse, BatchSubmitResponse, ClassifyRequest,
                      ClassifyResponse, HealthResponse, MatchRequest, MatchResponse,
                      ParseResponse, ScreenResponse)

logger = get_logger(__name__)

# In-memory batch job store (swap for Redis/RQ in production — see docs/deployment.md).
_BATCH_JOBS: Dict[str, Dict] = {}


def create_app():
    from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import JSONResponse, PlainTextResponse

    cfg = get_config()
    app = FastAPI(title=cfg.serving.api_title, version=cfg.serving.api_version)
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

    # ---- optional Prometheus metrics ----
    try:
        from prometheus_client import Counter, Histogram, generate_latest

        REQ = Counter("rs_requests_total", "Requests", ["endpoint"])
        LAT = Histogram("rs_latency_seconds", "Latency", ["endpoint"])
        _PROM = True
    except Exception:  # pragma: no cover
        REQ = LAT = None
        _PROM = False

    def _observe(endpoint: str, seconds: float):
        if _PROM:
            REQ.labels(endpoint).inc()
            LAT.labels(endpoint).observe(seconds)

    @app.get("/health", response_model=HealthResponse)
    def health():
        agent = get_screening_agent()
        return HealthResponse(
            status="ok",
            version=cfg.serving.api_version,
            models_loaded={
                "classifier": agent.classifier_tool.classifier is not None,
                "baseline": agent.classifier_tool.baseline is not None,
                "ranker": agent.ranker is not None,
            },
            model_versions={
                "classifier": agent.classifier_tool.version,
                "matcher": agent.matcher.version,
                "orchestrator": agent.orchestrator.name,
            },
        )

    @app.post("/parse", response_model=ParseResponse)
    async def parse(file: UploadFile = File(...)):
        t0 = time.perf_counter()
        raw = await file.read()
        agent = get_screening_agent()
        out = agent.parser.run(raw_bytes=raw, filename=file.filename or "resume")
        if not out.get("meta", {}).get("parse_ok", False):
            raise HTTPException(status_code=422, detail="Could not extract readable text (PARSE_EMPTY).")
        dt = time.perf_counter() - t0
        _observe("parse", dt)
        return ParseResponse(text=out["text"], meta=out["meta"], latency_ms=round(dt * 1000, 2))

    @app.post("/classify", response_model=ClassifyResponse)
    def classify(req: ClassifyRequest):
        t0 = time.perf_counter()
        agent = get_screening_agent()
        out = agent.classifier_tool.run(text=req.text)
        dt = time.perf_counter() - t0
        _observe("classify", dt)
        return ClassifyResponse(
            category=out.get("category", "UNKNOWN"), confidence=out.get("confidence", 0.0),
            topk=[list(t) for t in out.get("topk", [])], backend=out.get("backend", "unknown"),
            latency_ms=round(dt * 1000, 2), model_versions={"classifier": agent.classifier_tool.version},
        )

    @app.post("/match", response_model=MatchResponse)
    def match(req: MatchRequest):
        t0 = time.perf_counter()
        if len(req.resumes) > cfg.serving.max_batch_resumes:
            raise HTTPException(status_code=413, detail=f"Too many resumes (max {cfg.serving.max_batch_resumes}).")
        agent = get_screening_agent()
        result = agent.rank(req.jd_text, [r.model_dump() for r in req.resumes], top_k=req.top_k)
        dt = time.perf_counter() - t0
        _observe("match", dt)
        return MatchResponse(
            jd_skills_required=result["jd_skills_required"], ranking=result["ranking"],
            model_versions=result["model_versions"], latency_ms=round(dt * 1000, 2),
        )

    @app.post("/screen", response_model=ScreenResponse)
    async def screen(file: UploadFile = File(...), jd_text: str = Form(default=""),
                     bias_blind: bool = Form(default=False)):
        t0 = time.perf_counter()
        raw = await file.read()
        agent = get_screening_agent()
        state = agent.screen(raw_bytes=raw, filename=file.filename or "resume",
                             jd_text=jd_text or None, bias_blind=bias_blind,
                             resume_id=file.filename or "candidate")
        _observe("screen", time.perf_counter() - t0)
        d = state.to_dict()
        return ScreenResponse(**{k: d.get(k) for k in ScreenResponse.model_fields})

    # ---- async batch ----
    def _run_batch(job_id: str, jd_text: str, resumes: List[Dict], bias_blind: bool):
        agent = get_screening_agent()
        out = []
        for r in resumes:
            state = agent.screen(text=r.get("text"), filename=str(r.get("id", "resume")),
                                 jd_text=jd_text or None, resume_id=str(r.get("id", "resume")),
                                 bias_blind=bias_blind)
            out.append(state.to_dict())
            _BATCH_JOBS[job_id]["done"] += 1
        _BATCH_JOBS[job_id]["result"] = out
        _BATCH_JOBS[job_id]["status"] = "completed"

    @app.post("/batch", response_model=BatchSubmitResponse, status_code=202)
    def batch(req: MatchRequest):
        from starlette.background import BackgroundTask
        job_id = uuid.uuid4().hex[:12]
        resumes = [r.model_dump() for r in req.resumes]
        _BATCH_JOBS[job_id] = {"status": "running", "done": 0, "total": len(resumes), "result": None}
        resp = JSONResponse(
            status_code=202,
            content=BatchSubmitResponse(job_id=job_id, status="running", count=len(resumes)).model_dump(),
        )
        # Run the batch after the 202 response is sent.
        resp.background = BackgroundTask(_run_batch, job_id, req.jd_text, resumes, False)
        return resp

    @app.get("/batch/{job_id}", response_model=BatchStatusResponse)
    def batch_status(job_id: str):
        from fastapi import HTTPException
        job = _BATCH_JOBS.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Unknown job_id")
        return BatchStatusResponse(job_id=job_id, status=job["status"], done=job["done"],
                                   total=job["total"], result=job["result"])

    @app.get("/metrics")
    def metrics():
        if not _PROM:
            return PlainTextResponse("prometheus_client not installed", status_code=501)
        from prometheus_client import generate_latest
        return PlainTextResponse(generate_latest().decode("utf-8"))

    return app


app = create_app()

__all__ = ["app", "create_app"]

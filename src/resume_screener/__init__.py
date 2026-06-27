"""Resume Screening & Ranking System.

A production-oriented NLP system that parses resumes, classifies them into job
categories, extracts skills, ranks candidates against a job description and
wraps all of this in an agentic, multi-step screening workflow with a
deployable REST API and demo UI.

Public submodules
-----------------
* :mod:`resume_screener.data`        – loading, cleaning, parsing, PII handling
* :mod:`resume_screener.models`      – classifier, ranker, skill extractor, baselines
* :mod:`resume_screener.training`    – training / tuning / evaluation
* :mod:`resume_screener.agent`       – agentic screening pipeline + tools
* :mod:`resume_screener.api`         – FastAPI service
* :mod:`resume_screener.analysis`    – error analysis, fairness, latency
* :mod:`resume_screener.autoreport`  – auto report (PDF) + slides (PPTX)
* :mod:`resume_screener.monitoring`  – inference logs, drift reports
* :mod:`resume_screener.automation`  – one-button autopilot pipeline
"""

from __future__ import annotations

__version__ = "1.0.0"

__all__ = ["__version__"]

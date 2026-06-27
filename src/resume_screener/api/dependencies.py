"""Shared API dependencies: the screening-agent singleton + config loading.

Loading models once at startup (into a singleton) is the single biggest latency
lever for serving — see docs/deployment.md.
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Optional

from ..agent.screening_agent import ScreeningAgent, get_agent
from ..config import AppConfig, load_config
from ..logging_utils import get_logger

logger = get_logger(__name__)


@lru_cache(maxsize=1)
def get_config() -> AppConfig:
    path = os.environ.get("RESUME_INFER_CONFIG")
    if path and os.path.exists(path):
        logger.info("Loading config from %s", path)
        return load_config(path)
    return AppConfig()


def get_screening_agent() -> ScreeningAgent:
    """FastAPI dependency returning the process-wide agent singleton."""
    return get_agent(get_config())


__all__ = ["get_config", "get_screening_agent"]

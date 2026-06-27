"""Centralised, privacy-aware logging utilities.

This module provides a single ``get_logger`` entrypoint used across the whole
package so that every component emits consistent, timestamped, structured logs.

Design goals
------------
* **Reproducible experiment tracking** without heavyweight dependencies: every
  log line carries an ISO-8601 UTC timestamp, the logger name and the level.
* **Privacy by default**: ``redact_pii`` masks the most common personally
  identifiable information (emails, phone numbers) before anything touches a log
  sink. Resume text is sensitive — we never want raw PII in logs.
* **Optional JSONL run logging**: ``JsonlLogger`` appends one JSON object per
  event to a run file so experiments/inference can be replayed and monitored
  (used by the monitoring + drift modules).
"""

from __future__ import annotations

import json
import logging
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

# ─────────────────────────────────────────────────────────────────────────────
# Standard library logger
# ─────────────────────────────────────────────────────────────────────────────

_DEFAULT_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
_DEFAULT_DATEFMT = "%Y-%m-%dT%H:%M:%S%z"

_CONFIGURED = False


def configure_logging(level: Optional[str] = None) -> None:
    """Configure the root logging handler exactly once.

    The level can be overridden via the ``RESUME_SCREENER_LOG_LEVEL`` environment
    variable (defaults to ``INFO``).
    """
    global _CONFIGURED
    if _CONFIGURED:
        return
    resolved = (level or os.environ.get("RESUME_SCREENER_LOG_LEVEL", "INFO")).upper()
    # Logs go to STDERR so STDOUT stays clean for pipeable CLI/JSON output.
    handler = logging.StreamHandler(stream=sys.stderr)
    handler.setFormatter(logging.Formatter(fmt=_DEFAULT_FORMAT, datefmt=_DEFAULT_DATEFMT))
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(getattr(logging, resolved, logging.INFO))
    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    """Return a configured logger for ``name`` (e.g. ``__name__``)."""
    configure_logging()
    return logging.getLogger(name)


# ─────────────────────────────────────────────────────────────────────────────
# PII redaction
# ─────────────────────────────────────────────────────────────────────────────

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
# International-ish phone numbers (7+ digits, optional separators / country code).
_PHONE_RE = re.compile(r"(?<!\d)(\+?\d[\d\-\.\s\(\)]{6,}\d)(?!\d)")
_URL_RE = re.compile(r"https?://\S+")


def redact_pii(text: str) -> str:
    """Mask emails, phone numbers and URLs in ``text``.

    This is a *defence in depth* heuristic, not a guarantee. The data layer also
    anonymises resumes; logs should never be the first line of PII defence.
    """
    if not text:
        return text
    text = _EMAIL_RE.sub("[EMAIL]", text)
    text = _URL_RE.sub("[URL]", text)
    text = _PHONE_RE.sub("[PHONE]", text)
    return text


# ─────────────────────────────────────────────────────────────────────────────
# JSONL run logger (lightweight experiment / inference tracking)
# ─────────────────────────────────────────────────────────────────────────────


def utc_now_iso() -> str:
    """Timezone-aware ISO-8601 UTC timestamp (safe for filenames when sanitised)."""
    return datetime.now(timezone.utc).isoformat()


def utc_stamp() -> str:
    """Filesystem-safe UTC timestamp, e.g. ``20260626-101530``."""
    return datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")


class JsonlLogger:
    """Append-only JSONL event logger used for inference/monitoring logs.

    Each call to :meth:`log` writes one self-contained JSON object. PII fields
    are redacted automatically when ``redact=True``.
    """

    def __init__(self, path: str | os.PathLike, redact: bool = True) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.redact = redact

    def log(self, event: str, **fields: Any) -> Dict[str, Any]:
        record: Dict[str, Any] = {"ts": utc_now_iso(), "event": event}
        for key, value in fields.items():
            if self.redact and isinstance(value, str) and key in {"text", "resume_text", "query"}:
                value = redact_pii(value)
            record[key] = value
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record


__all__ = [
    "configure_logging",
    "get_logger",
    "redact_pii",
    "JsonlLogger",
    "utc_now_iso",
    "utc_stamp",
]

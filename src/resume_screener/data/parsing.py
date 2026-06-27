"""Resume parsing (PDF / DOCX / TXT) + PII handling.

Parsing strategy (graceful degradation, never hard-crash on a bad file):
  * ``.pdf``  → pdfplumber (MIT-friendly, robust on columns/tables); falls back
                to PyMuPDF (``fitz``) if pdfplumber is unavailable or empty.
  * ``.docx`` → python-docx (paragraphs + tables).
  * ``.txt``  → decoded with best-effort charset detection.
Optional dependencies are imported lazily so the package still imports (and the
rule-based agent still runs) even if a given parser is not installed.

PII handling (assignment §9 — Data Privacy):
  * ``extract_contact`` pulls structured contact fields (for audit only).
  * ``anonymize`` masks emails / phones / URLs.
  * ``bias_blind`` additionally strips name + gender/age/school proxies so the
    scoring path can run "bias-blind" (fairness, EU AI Act high-risk hiring).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

from ..logging_utils import get_logger, redact_pii
from .preprocessing import clean_text

logger = get_logger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Regexes for contact / PII
# ─────────────────────────────────────────────────────────────────────────────

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
PHONE_RE = re.compile(r"(?<!\d)(\+?\d[\d\-\.\s\(\)]{6,}\d)(?!\d)")
URL_RE = re.compile(r"(https?://\S+|www\.\S+|(?:linkedin|github)\.com/\S+)", re.I)
# Gender / age proxies that a bias-blind pipeline should remove.
_GENDER_RE = re.compile(r"\b(male|female|man|woman|he/him|she/her|they/them|gender)\b", re.I)
_AGE_RE = re.compile(r"\b(age[:\s]*\d{1,2}|\d{1,2}\s*years?\s*old|date of birth|dob)\b", re.I)
_NAME_LINE_RE = re.compile(r"^\s*(name|full name)\s*[:\-]\s*(.+)$", re.I | re.M)


@dataclass
class ParsedResume:
    """Result of parsing one resume file."""
    text: str
    meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return bool(self.text and len(self.text.strip()) >= 30)


# ─────────────────────────────────────────────────────────────────────────────
# Format-specific extractors (lazy imports)
# ─────────────────────────────────────────────────────────────────────────────

def _extract_pdf(raw: bytes) -> str:
    # Primary: pdfplumber
    try:
        import io
        import pdfplumber  # type: ignore

        parts = []
        with pdfplumber.open(io.BytesIO(raw)) as pdf:
            for page in pdf.pages:
                parts.append(page.extract_text() or "")
        text = "\n".join(parts)
        if text.strip():
            return text
    except Exception as exc:  # pragma: no cover - depends on optional dep
        logger.debug("pdfplumber failed (%s); trying PyMuPDF", exc)
    # Fallback: PyMuPDF / fitz
    try:
        import fitz  # type: ignore

        doc = fitz.open(stream=raw, filetype="pdf")
        text = "\n".join(page.get_text() for page in doc)
        return text
    except Exception as exc:  # pragma: no cover
        logger.warning("PDF extraction failed: %s", exc)
        return ""


def _extract_docx(raw: bytes) -> str:
    try:
        import io
        import docx  # type: ignore

        document = docx.Document(io.BytesIO(raw))
        parts = [p.text for p in document.paragraphs]
        for table in document.tables:
            for row in table.rows:
                parts.append(" | ".join(cell.text for cell in row.cells))
        return "\n".join(parts)
    except Exception as exc:  # pragma: no cover
        logger.warning("DOCX extraction failed: %s", exc)
        return ""


def _extract_txt(raw: bytes) -> str:
    for enc in ("utf-8", "latin-1", "cp1252"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="ignore")


# ─────────────────────────────────────────────────────────────────────────────
# Public parse API
# ─────────────────────────────────────────────────────────────────────────────

def _detect_kind(raw: bytes, filename: str) -> str:
    name = (filename or "").lower()
    if name.endswith(".pdf") or raw[:5] == b"%PDF-":
        return "pdf"
    if name.endswith(".docx") or raw[:2] == b"PK":
        return "docx"
    return "txt"


def parse_bytes(raw: bytes, filename: str = "resume", max_chars: int = 20000) -> ParsedResume:
    """Parse raw file bytes into normalised resume text + metadata."""
    kind = _detect_kind(raw, filename)
    if kind == "pdf":
        raw_text = _extract_pdf(raw)
    elif kind == "docx":
        raw_text = _extract_docx(raw)
    else:
        raw_text = _extract_txt(raw)

    text = clean_text(raw_text, max_chars=max_chars)
    contact = extract_contact(raw_text)
    meta = {
        "filename": filename,
        "kind": kind,
        "n_chars": len(text),
        "has_email": bool(contact.get("emails")),
        "has_phone": bool(contact.get("phones")),
        "parse_ok": bool(text and len(text.strip()) >= 30),
    }
    return ParsedResume(text=text, meta=meta)


def parse_file(path: str | Path, max_chars: int = 20000) -> ParsedResume:
    p = Path(path)
    return parse_bytes(p.read_bytes(), filename=p.name, max_chars=max_chars)


# ─────────────────────────────────────────────────────────────────────────────
# PII extraction / anonymisation
# ─────────────────────────────────────────────────────────────────────────────

def extract_contact(text: str) -> Dict[str, Any]:
    """Extract structured contact fields. Used for audit/metadata only."""
    if not text:
        return {"emails": [], "phones": [], "urls": []}
    emails = EMAIL_RE.findall(text)
    phones = [p.strip() for p in PHONE_RE.findall(text)]
    urls = [u for u in URL_RE.findall(text)]
    # collapse possible tuple matches from URL_RE alternation
    urls = [u if isinstance(u, str) else next((x for x in u if x), "") for u in urls]
    return {
        "emails": sorted(set(emails)),
        "phones": sorted(set(phones)),
        "urls": sorted(set(filter(None, urls))),
    }


def anonymize(text: str) -> str:
    """Mask the most common direct identifiers (emails / phones / URLs)."""
    return redact_pii(text)


def bias_blind(text: str) -> str:
    """Aggressively strip identity signals for bias-blind scoring.

    Removes emails/phones/URLs (via :func:`anonymize`) and additionally masks
    explicit name lines and gender/age proxies. This is a best-effort heuristic
    that supports the fairness story; it is not a substitute for a dedicated PII
    engine (Presidio) in production — see docs/privacy_robustness.md.
    """
    text = anonymize(text)
    text = _NAME_LINE_RE.sub("Name: [REDACTED]", text)
    text = _GENDER_RE.sub("[GENDER]", text)
    text = _AGE_RE.sub("[AGE]", text)
    return text


__all__ = [
    "ParsedResume",
    "parse_bytes",
    "parse_file",
    "extract_contact",
    "anonymize",
    "bias_blind",
    "EMAIL_RE",
    "PHONE_RE",
]

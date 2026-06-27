"""Text cleaning / normalisation shared by training, parsing and inference.

Resumes are noisy: PDF extraction leaves hyphenated line-breaks, ligatures,
inconsistent whitespace, bullet glyphs and page artefacts. We normalise all of
this *deterministically* so the same text reaches the model at train and serve
time (train/serve skew is a classic silent bug).
"""

from __future__ import annotations

import re
import unicodedata
from typing import Optional

# Characters frequently emitted by PDF extractors that we collapse to ASCII.
_BULLET_CHARS = "•‣◦▪▫●○∙·–—►■"
_LIGATURES = {
    "ﬁ": "fi", "ﬂ": "fl", "ﬀ": "ff", "ﬃ": "ffi", "ﬄ": "ffl",
    "“": '"', "”": '"', "‘": "'", "’": "'", " ": " ",
}

_MULTISPACE_RE = re.compile(r"[ \t\f\v]+")
_MULTINEWLINE_RE = re.compile(r"\n{3,}")
# Word split across a line break by a hyphen:  "experi-\nence" -> "experience"
_DEHYPHEN_RE = re.compile(r"(\w)-\n(\w)")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def _replace_ligatures(text: str) -> str:
    for src, dst in _LIGATURES.items():
        text = text.replace(src, dst)
    return text


def dehyphenate(text: str) -> str:
    """Re-join words that a PDF split across lines with a trailing hyphen."""
    return _DEHYPHEN_RE.sub(r"\1\2", text)


def normalize_whitespace(text: str) -> str:
    """Collapse runs of spaces/tabs and excessive blank lines."""
    text = _MULTISPACE_RE.sub(" ", text)
    text = _MULTINEWLINE_RE.sub("\n\n", text)
    # strip trailing spaces on each line
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    return text.strip()


def clean_text(text: Optional[str], max_chars: int = 20000) -> str:
    """Full normalisation pipeline applied to every resume / document.

    Steps: Unicode NFKC → ligature/bullet normalisation → de-hyphenation →
    control-char removal → whitespace collapse → length cap.
    """
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = _replace_ligatures(text)
    for ch in _BULLET_CHARS:
        text = text.replace(ch, " ")
    text = dehyphenate(text)
    text = _CONTROL_RE.sub(" ", text)
    text = normalize_whitespace(text)
    if max_chars and len(text) > max_chars:
        text = text[:max_chars]
    return text


def normalize_label(label: str) -> str:
    """Canonicalise a category label (upper-snake, trimmed)."""
    if label is None:
        return ""
    return re.sub(r"\s+", "-", str(label).strip().upper())


__all__ = [
    "clean_text",
    "dehyphenate",
    "normalize_whitespace",
    "normalize_label",
]

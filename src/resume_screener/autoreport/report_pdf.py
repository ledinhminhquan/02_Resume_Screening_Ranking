"""Automatic PDF report generator for the Resume Screening & Ranking System.

This module assembles a 10–15 page *submission report* PDF entirely from
artifacts already produced by the rest of the package:

* **Narrative** is pulled from the markdown design documents in ``docs/`` (problem
  definition, data, model selection, agent architecture, deployment, continual
  learning, privacy/robustness, ethics, project plan, fairness). We render a
  lightweight subset of markdown (headings, paragraphs, bullet/numbered lists,
  fenced code, and pipe tables) — no external markdown dependency required.
* **Charts** are embedded from :func:`resume_screener.autoreport.charts.build_all_charts`
  (evaluation curves, confusion matrix, latency, fairness …) when that module
  and its artifacts are available.
* A **headline metrics table** is built from the most recent ``eval.json`` under
  ``runs/`` (written by :func:`resume_screener.training.evaluate.evaluate`).

Design constraints honoured here
--------------------------------
* **Lazy + graceful**: ``reportlab`` and ``matplotlib``-backed chart building are
  imported lazily *inside* functions. A missing optional dependency never raises
  — it logs a warning and we either skip that section or fall back to a Markdown
  document so the autopilot can always complete.
* **Privacy**: we only ever read aggregate metrics and the (non-PII) design docs.
  No raw resume text is written into the report.

Public API
----------
``generate_report(cfg, title=None, author=None, out_path=None) -> pathlib.Path``
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..config import AppConfig, artifacts_dir, ensure_dirs, run_dir
from ..logging_utils import get_logger, utc_stamp

logger = get_logger(__name__)

__all__ = ["generate_report"]


# ─────────────────────────────────────────────────────────────────────────────
# Which design docs make up the narrative, and the human-friendly section titles
# we print above each. Order here is the order they appear in the PDF.
# ─────────────────────────────────────────────────────────────────────────────

_DOC_SECTIONS: List[Tuple[str, str]] = [
    ("problem_definition.md", "Problem Definition"),
    ("data_description.md", "Data Description"),
    ("model_selection.md", "Model Selection & Optimization"),
    ("agent_architecture.md", "Agentic Architecture"),
    ("deployment.md", "Deployment"),
    ("continual_learning_monitoring.md", "Continual Learning & Monitoring"),
    ("privacy_robustness.md", "Privacy & Robustness"),
    ("ethics_statement.md", "Ethics Statement"),
    ("fairness_evaluation.md", "Fairness Evaluation"),
    ("project_plan.md", "Project Plan"),
]

# To keep the report inside the 10–15 page target we cap how much of each (often
# very long) markdown doc we render. The docs are written so the most important
# material is front-loaded, so a head-truncation reads cleanly. With ~10 design
# docs each contributing roughly a page, this lands the body around 10–13 pages;
# the title page + metrics/figures pages bring the total into the target band.
# Empirically (A4, 10 docs) this yields a ~12-page body; the title page and the
# metrics/figures page bring the total to ~13–15, inside the 10–15 target.
_MAX_BLOCKS_PER_DOC = 11


# ─────────────────────────────────────────────────────────────────────────────
# Locating the docs directory
# ─────────────────────────────────────────────────────────────────────────────

def _docs_dir() -> Optional[Path]:
    """Best-effort resolution of the repository ``docs/`` directory.

    The package lives at ``<repo>/src/resume_screener``; docs live at
    ``<repo>/docs``. We also try the current working directory as a fallback so
    the report still works when run from an unusual location.
    """
    here = Path(__file__).resolve()
    candidates = [
        # <repo>/src/resume_screener/autoreport/report_pdf.py -> parents[3] == <repo>
        here.parents[3] / "docs",
        here.parents[2] / "docs",
        Path.cwd() / "docs",
        Path.cwd().parent / "docs",
    ]
    for cand in candidates:
        try:
            if cand.is_dir():
                return cand
        except OSError:  # pragma: no cover - defensive
            continue
    logger.warning("Could not locate a docs/ directory for the report narrative.")
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Minimal Markdown parsing → a list of structured blocks
# ─────────────────────────────────────────────────────────────────────────────
#
# We deliberately avoid a markdown dependency. Each block is a small dict with a
# ``type`` the renderers below know how to handle:
#   {"type": "heading", "level": int, "text": str}
#   {"type": "para",    "text": str}
#   {"type": "bullet",  "items": [str, ...]}
#   {"type": "ordered", "items": [str, ...]}
#   {"type": "code",    "text": str}
#   {"type": "table",   "header": [str], "rows": [[str], ...]}

# Inline-code is handled separately (it must be protected from emphasis parsing),
# so it is not in this list. The emphasis patterns are deliberately conservative:
# the open/close marker must hug the inner text (``*word*`` not ``* word *``) so a
# stray bullet/maths asterisk does not start a span that bleeds across the line.
_INLINE_PATTERNS = [
    (re.compile(r"\*\*(\S(?:[^*]*\S)?)\*\*"), r"<b>\1</b>"),       # bold
    (re.compile(r"__(\S(?:[^_]*\S)?)__"), r"<b>\1</b>"),          # bold (alt)
    (re.compile(r"(?<!\*)\*(\S(?:[^*]*\S)?)\*(?!\*)"), r"<i>\1</i>"),  # italic
    (re.compile(r"\[([^\]]+)\]\(([^)]+)\)"), r"\1"),              # link -> text
]

# Matches an inline-code span ``like this`` so we can protect it from the
# emphasis pass (an underscore/asterisk inside code must stay literal).
_INLINE_CODE_RE = re.compile(r"`([^`]+)`")


def _escape_xml(text: str) -> str:
    """Escape characters that would break reportlab's mini-HTML paragraph markup."""
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def _inline_md(text: str) -> str:
    """Convert a single line of inline markdown to reportlab paragraph markup.

    Pipeline:
      1. Pull out inline-code spans and replace them with opaque placeholders so
         emphasis parsing cannot reach inside them (and an underscore/asterisk in
         code stays literal).
      2. Escape XML on the remaining text, then apply the whitelisted emphasis
         patterns (``<b>``/``<i>``).
      3. Re-insert each code span as ``<font face='Courier'>…</font>``.

    Because emphasis never sees the code spans, we can no longer produce the
    overlapping ``<font>…<i>…</font>…</i>`` markup that reportlab rejects. As a
    final guard, :func:`_safe_paragraph` falls back to plain text if any markup
    still fails to parse.
    """
    # 1) Protect inline-code spans with placeholders unlikely to occur in text.
    code_spans: List[str] = []

    def _stash(match: "re.Match[str]") -> str:
        code_spans.append(match.group(1))
        return f"\x00CODE{len(code_spans) - 1}\x00"

    text = _INLINE_CODE_RE.sub(_stash, text)

    # 2) Escape XML, then apply emphasis to the (code-free) text.
    text = _escape_xml(text)
    for pattern, repl in _INLINE_PATTERNS:
        text = pattern.sub(repl, text)

    # 3) Restore code spans as monospace, escaping their contents.
    for idx, raw in enumerate(code_spans):
        text = text.replace(
            f"\x00CODE{idx}\x00",
            f"<font face='Courier'>{_escape_xml(raw)}</font>",
        )
    return text


def _strip_md_cell(cell: str) -> str:
    """Clean a single markdown table cell to inline-rendered text."""
    return _inline_md(cell.strip())


def _is_table_separator(line: str) -> bool:
    """True for the ``|---|:--:|`` style separator row under a table header."""
    stripped = line.strip().strip("|")
    if not stripped:
        return False
    parts = [p.strip() for p in stripped.split("|")]
    return all(p and set(p) <= set("-: ") for p in parts)


def _parse_markdown(md_text: str, max_blocks: int = _MAX_BLOCKS_PER_DOC) -> List[Dict[str, Any]]:
    """Parse a markdown string into a flat list of render blocks.

    This intentionally supports only the constructs used by our design docs.
    Unknown syntax degrades to plain paragraph text rather than failing.
    """
    blocks: List[Dict[str, Any]] = []
    lines = md_text.replace("\r\n", "\n").split("\n")
    i = 0
    n = len(lines)

    while i < n and len(blocks) < max_blocks:
        line = lines[i]
        stripped = line.strip()

        # Blank line → block separator.
        if not stripped:
            i += 1
            continue

        # Fenced code block (``` ... ```).
        if stripped.startswith("```"):
            i += 1
            code_lines: List[str] = []
            while i < n and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            i += 1  # skip the closing fence
            if code_lines:
                blocks.append({"type": "code", "text": "\n".join(code_lines)})
            continue

        # Headings (#, ##, ...).
        heading = re.match(r"^(#{1,6})\s+(.*)$", stripped)
        if heading:
            level = len(heading.group(1))
            text = heading.group(2).strip().rstrip("#").strip()
            blocks.append({"type": "heading", "level": level, "text": text})
            i += 1
            continue

        # Horizontal rule → skip (visual noise in a PDF).
        if re.fullmatch(r"(\*\s*){3,}|(-\s*){3,}|(_\s*){3,}", stripped):
            i += 1
            continue

        # Blockquote → render as an indented paragraph (drop the leading '>').
        if stripped.startswith(">"):
            quote_lines: List[str] = []
            while i < n and lines[i].strip().startswith(">"):
                quote_lines.append(lines[i].strip()[1:].strip())
                i += 1
            blocks.append({"type": "para", "text": " ".join(quote_lines).strip()})
            continue

        # Pipe table: a header row followed by a separator row.
        if stripped.startswith("|") and i + 1 < n and _is_table_separator(lines[i + 1]):
            header = [c for c in (cell.strip() for cell in stripped.strip("|").split("|"))]
            rows: List[List[str]] = []
            i += 2  # consume header + separator
            while i < n and lines[i].strip().startswith("|"):
                cells = [cell.strip() for cell in lines[i].strip().strip("|").split("|")]
                # Pad/truncate to the header width so the grid is rectangular.
                if len(cells) < len(header):
                    cells += [""] * (len(header) - len(cells))
                rows.append(cells[: len(header)])
                i += 1
            blocks.append({"type": "table", "header": header, "rows": rows})
            continue

        # Unordered list.
        if re.match(r"^[-*+]\s+", stripped):
            items: List[str] = []
            while i < n and re.match(r"^[-*+]\s+", lines[i].strip()):
                items.append(re.sub(r"^[-*+]\s+", "", lines[i].strip()))
                i += 1
            blocks.append({"type": "bullet", "items": items})
            continue

        # Ordered list.
        if re.match(r"^\d+[.)]\s+", stripped):
            items = []
            while i < n and re.match(r"^\d+[.)]\s+", lines[i].strip()):
                items.append(re.sub(r"^\d+[.)]\s+", "", lines[i].strip()))
                i += 1
            blocks.append({"type": "ordered", "items": items})
            continue

        # Otherwise: gather a paragraph (consecutive non-blank, non-structural lines).
        para_lines: List[str] = []
        while i < n:
            cur = lines[i].strip()
            if (
                not cur
                or cur.startswith("#")
                or cur.startswith("```")
                or cur.startswith("|")
                or cur.startswith(">")
                or re.match(r"^[-*+]\s+", cur)
                or re.match(r"^\d+[.)]\s+", cur)
            ):
                break
            para_lines.append(cur)
            i += 1
        if para_lines:
            blocks.append({"type": "para", "text": " ".join(para_lines)})

    return blocks


# ─────────────────────────────────────────────────────────────────────────────
# Artifact / metrics discovery
# ─────────────────────────────────────────────────────────────────────────────

def _latest_eval() -> Optional[Dict[str, Any]]:
    """Return the most recent ``eval.json`` payload under ``runs/eval-*``."""
    base = run_dir()
    try:
        eval_dirs = sorted(
            (p for p in base.glob("eval-*") if p.is_dir()),
            key=lambda p: p.name,
        )
    except OSError:
        return None
    for d in reversed(eval_dirs):
        f = d / "eval.json"
        if f.exists():
            try:
                return json.loads(f.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                logger.warning("Could not parse %s (%s).", f, exc)
    return None


def _metrics_table_data(eval_payload: Optional[Dict[str, Any]]) -> Optional[List[List[str]]]:
    """Build a simple [[header], [row], ...] table from an eval payload.

    Columns: Model · Accuracy · Macro-F1 · Weighted-F1. Returns ``None`` when no
    usable metrics are available.
    """
    if not eval_payload:
        return None
    models = eval_payload.get("models") or {}
    if not models:
        return None

    pretty = {"tfidf_baseline": "TF-IDF baseline", "transformer": "Transformer"}
    table: List[List[str]] = [["Model", "Accuracy", "Macro-F1", "Weighted-F1"]]
    for name, metrics in models.items():
        if not isinstance(metrics, dict):
            continue

        def _fmt(key: str) -> str:
            val = metrics.get(key)
            return f"{val:.3f}" if isinstance(val, (int, float)) else "—"

        table.append([
            pretty.get(name, name),
            _fmt("accuracy"),
            _fmt("macro_f1"),
            _fmt("weighted_f1"),
        ])
    return table if len(table) > 1 else None


def _build_charts() -> Dict[str, Path]:
    """Lazily build all report charts, returning ``{name: png_path}``.

    Imports the (optional) ``autoreport.charts`` module and matplotlib-backed
    builders lazily. Any failure (module absent, no artifacts, matplotlib
    missing) degrades to an empty dict so the report still renders.
    """
    try:
        from . import charts as charts_mod  # type: ignore
    except Exception as exc:  # pragma: no cover - optional sibling module
        logger.warning("autoreport.charts unavailable; skipping charts (%s).", exc)
        return {}

    try:
        loader = getattr(charts_mod, "load_all_artifacts", None)
        builder = getattr(charts_mod, "build_all_charts", None)
        if builder is None:
            logger.warning("charts.build_all_charts missing; skipping charts.")
            return {}
        artifacts = loader() if callable(loader) else {}
        result = builder(artifacts)
    except Exception as exc:
        logger.warning("Chart generation failed; continuing without charts (%s).", exc)
        return {}

    # Normalise whatever the builder returned into {str: Path-to-existing-png}.
    charts: Dict[str, Path] = {}
    if isinstance(result, dict):
        items = result.items()
    elif isinstance(result, (list, tuple)):
        items = ((f"chart_{idx}", v) for idx, v in enumerate(result))
    else:
        return {}
    for name, value in items:
        try:
            p = Path(value)
        except TypeError:
            continue
        if p.exists() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".gif"}:
            charts[str(name)] = p
    return charts


# ─────────────────────────────────────────────────────────────────────────────
# Markdown fallback (used when reportlab is unavailable)
# ─────────────────────────────────────────────────────────────────────────────

def _write_markdown_fallback(
    out_dir: Path,
    title: str,
    author: str,
    date_str: str,
    docs: List[Tuple[str, str]],
    metrics_table: Optional[List[List[str]]],
    charts: Dict[str, Path],
) -> Path:
    """Concatenate the narrative + metrics into a single Markdown file.

    Returned when ``reportlab`` cannot be imported so the autopilot still yields
    a coherent, self-contained report artifact.
    """
    parts: List[str] = [
        f"# {title}",
        "",
        f"**Author:** {author}  ",
        f"**Date:** {date_str}",
        "",
        "> Auto-generated submission report. `reportlab` was not available, so this",
        "> Markdown fallback was produced in place of a PDF.",
        "",
        "---",
        "",
    ]

    if metrics_table:
        parts.append("## Headline Metrics")
        parts.append("")
        header = metrics_table[0]
        parts.append("| " + " | ".join(header) + " |")
        parts.append("| " + " | ".join(["---"] * len(header)) + " |")
        for row in metrics_table[1:]:
            parts.append("| " + " | ".join(row) + " |")
        parts.append("")

    if charts:
        parts.append("## Figures")
        parts.append("")
        for name, path in charts.items():
            parts.append(f"- **{name}**: `{path}`")
        parts.append("")

    # Append each design doc verbatim (it is already markdown). We re-read the
    # files here so this helper stays independent of the PDF parsing pass.
    docs_dir = _docs_dir()
    for filename, section_title in docs:
        parts.append("---")
        parts.append("")
        parts.append(f"# {section_title}")
        parts.append("")
        if docs_dir is not None:
            f = docs_dir / filename
            if f.exists():
                try:
                    parts.append(f.read_text(encoding="utf-8"))
                except OSError:
                    parts.append("_(document unavailable)_")
            else:
                parts.append("_(document not found)_")
        else:
            parts.append("_(docs directory not found)_")
        parts.append("")

    out_path = out_dir / "report.md"
    out_path.write_text("\n".join(parts), encoding="utf-8")
    logger.warning("reportlab unavailable — wrote Markdown fallback to %s", out_path)
    return out_path


# ─────────────────────────────────────────────────────────────────────────────
# reportlab flowable construction
# ─────────────────────────────────────────────────────────────────────────────

def _make_styles():
    """Create the paragraph styles used throughout the report."""
    from reportlab.lib.enums import TA_CENTER
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet

    styles = getSampleStyleSheet()
    # Title page styles.
    # NOTE: all custom styles are prefixed ``RR`` (report-render) so they never
    # collide with the built-in styles already present in the sample stylesheet
    # (e.g. ``Code``, ``Title``, ``Heading1`` …).
    styles.add(ParagraphStyle(
        name="RRTitle", parent=styles["Title"], fontSize=26, leading=32,
        spaceAfter=18, alignment=TA_CENTER,
    ))
    styles.add(ParagraphStyle(
        name="RRSubtitle", parent=styles["Normal"], fontSize=14, leading=20,
        alignment=TA_CENTER, textColor="#444444",
    ))
    # Section heading levels (h1 begins a new doc; h2/h3 are sub-headings).
    styles.add(ParagraphStyle(
        name="RRH1", parent=styles["Heading1"], fontSize=18, leading=22,
        spaceBefore=10, spaceAfter=8,
    ))
    styles.add(ParagraphStyle(
        name="RRH2", parent=styles["Heading2"], fontSize=14, leading=18,
        spaceBefore=8, spaceAfter=6,
    ))
    styles.add(ParagraphStyle(
        name="RRH3", parent=styles["Heading3"], fontSize=12, leading=16,
        spaceBefore=6, spaceAfter=4,
    ))
    styles.add(ParagraphStyle(
        name="RRBody", parent=styles["BodyText"], fontSize=9.5, leading=13,
        spaceAfter=6,
    ))
    styles.add(ParagraphStyle(
        name="RRCode", parent=styles["Code"], fontSize=7.5, leading=9,
        leftIndent=8, backColor="#f4f4f4",
    ))
    styles.add(ParagraphStyle(
        name="RRCaption", parent=styles["Normal"], fontSize=8, leading=10,
        alignment=TA_CENTER, textColor="#666666", spaceBefore=2, spaceAfter=10,
    ))
    return styles


def _safe_paragraph(markup: str, style, raw_fallback: str = None):
    """Build a reportlab ``Paragraph`` that never raises on malformed markup.

    ``markup`` is the inline-rendered text (may contain ``<b>``/``<i>``/``<font>``
    tags). If reportlab's mini-HTML parser rejects it — e.g. overlapping emphasis
    spans we failed to normalise — we retry with the plain, fully-escaped text so
    the report still renders that paragraph (just without styling).
    """
    from reportlab.platypus import Paragraph

    try:
        return Paragraph(markup, style)
    except Exception:
        plain = raw_fallback if raw_fallback is not None else re.sub(r"<[^>]+>", "", markup)
        try:
            return Paragraph(_escape_xml(plain), style)
        except Exception:
            # Last resort: an empty paragraph keeps the document well-formed.
            return Paragraph("", style)


def _block_to_flowables(block: Dict[str, Any], styles) -> List[Any]:
    """Convert a single parsed markdown block into reportlab flowables."""
    from reportlab.lib import colors
    from reportlab.platypus import Preformatted, Spacer, Table, TableStyle

    btype = block.get("type")
    flows: List[Any] = []

    if btype == "heading":
        level = block.get("level", 2)
        style = {1: styles["RRH1"], 2: styles["RRH2"]}.get(level, styles["RRH3"])
        raw = block.get("text", "")
        flows.append(_safe_paragraph(_inline_md(raw), style, raw_fallback=raw))

    elif btype == "para":
        text = block.get("text", "").strip()
        if text:
            flows.append(_safe_paragraph(_inline_md(text), styles["RRBody"], raw_fallback=text))

    elif btype in ("bullet", "ordered"):
        items = block.get("items", [])
        for idx, item in enumerate(items, start=1):
            bullet = "&bull;" if btype == "bullet" else f"{idx}."
            flows.append(_safe_paragraph(
                f"{bullet}&nbsp;&nbsp;{_inline_md(item)}", styles["RRBody"],
                raw_fallback=f"- {item}",
            ))

    elif btype == "code":
        # Trim very long code blocks so a single diagram can't blow the page budget.
        code_text = block.get("text", "")
        code_lines = code_text.split("\n")
        if len(code_lines) > 28:
            code_lines = code_lines[:28] + ["… (truncated)"]
        flows.append(Preformatted("\n".join(code_lines), styles["RRCode"]))
        flows.append(Spacer(1, 4))

    elif btype == "table":
        header = block.get("header", [])
        rows = block.get("rows", [])
        if header:
            # Render cells as Paragraphs so long text wraps inside the column.
            cell_style = styles["RRBody"]
            data = [[_safe_paragraph(_strip_md_cell(c), cell_style, raw_fallback=c) for c in header]]
            for row in rows[:40]:  # guard against pathologically long tables
                data.append([_safe_paragraph(_strip_md_cell(c), cell_style, raw_fallback=c) for c in row])
            tbl = Table(data, repeatRows=1, hAlign="LEFT")
            tbl.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2f4f6f")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cccccc")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f3f6fa")]),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ("TOPPADDING", (0, 0), (-1, -1), 2),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
            ]))
            flows.append(tbl)
            flows.append(Spacer(1, 8))

    return flows


def _title_page(story: List[Any], styles, title: str, author: str, date_str: str,
                project_title: str) -> None:
    """Append title-page flowables to the story."""
    from reportlab.platypus import Paragraph, Spacer

    story.append(Spacer(1, 140))
    story.append(Paragraph(_escape_xml(title), styles["RRTitle"]))
    story.append(Spacer(1, 8))
    story.append(Paragraph(_escape_xml(project_title), styles["RRSubtitle"]))
    story.append(Spacer(1, 40))
    story.append(Paragraph(f"Author: <b>{_escape_xml(author)}</b>", styles["RRSubtitle"]))
    story.append(Paragraph(f"Date: {_escape_xml(date_str)}", styles["RRSubtitle"]))
    story.append(Spacer(1, 24))
    story.append(Paragraph(
        "Auto-generated submission report — narrative, metrics and figures "
        "compiled from project artifacts.",
        styles["RRCaption"],
    ))


def _metrics_section(story: List[Any], styles, metrics_table: List[List[str]],
                     eval_payload: Optional[Dict[str, Any]]) -> None:
    """Append the headline metrics table (and a short caption) to the story."""
    from reportlab.lib import colors
    from reportlab.platypus import Paragraph, Spacer, Table, TableStyle

    story.append(Paragraph("Headline Evaluation Metrics", styles["RRH1"]))

    data = [list(metrics_table[0])] + [list(r) for r in metrics_table[1:]]
    tbl = Table(data, repeatRows=1, hAlign="LEFT")
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2f4f6f")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#bbbbbb")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eef2f7")]),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(tbl)

    caption_bits = []
    if eval_payload:
        split = eval_payload.get("split")
        n = eval_payload.get("n_examples")
        lift = eval_payload.get("transformer_lift_macro_f1")
        if split and n:
            caption_bits.append(f"Computed on the <b>{_escape_xml(str(split))}</b> split (n={n}).")
        if isinstance(lift, (int, float)):
            caption_bits.append(f"Transformer macro-F1 lift over baseline: <b>{lift:+.3f}</b>.")
    if caption_bits:
        story.append(Spacer(1, 4))
        story.append(Paragraph(" ".join(caption_bits), styles["RRCaption"]))
    story.append(Spacer(1, 10))


def _charts_section(story: List[Any], styles, charts: Dict[str, Path]) -> None:
    """Append each generated chart as a scaled Image with a caption."""
    from reportlab.lib.units import inch
    from reportlab.platypus import Image, Paragraph, Spacer

    story.append(Paragraph("Figures", styles["RRH1"]))
    for name, path in charts.items():
        try:
            img = Image(str(path))
            # Scale to fit the printable width (~6.5in) preserving aspect ratio.
            max_w = 6.3 * inch
            if img.drawWidth > max_w:
                scale = max_w / float(img.drawWidth)
                img.drawWidth = max_w
                img.drawHeight = img.drawHeight * scale
            # Cap height so a single tall figure does not consume a whole page.
            max_h = 4.3 * inch
            if img.drawHeight > max_h:
                scale = max_h / float(img.drawHeight)
                img.drawHeight = max_h
                img.drawWidth = img.drawWidth * scale
            img.hAlign = "CENTER"
            story.append(img)
            pretty = name.replace("_", " ").replace("-", " ").strip().title()
            story.append(Paragraph(_escape_xml(pretty), styles["RRCaption"]))
        except Exception as exc:  # pragma: no cover - bad/corrupt image
            logger.warning("Skipping chart %s (%s).", name, exc)
    story.append(Spacer(1, 6))


def _on_page(canvas, doc) -> None:
    """Page footer: a centred page number (skipped on the title page)."""
    page_num = canvas.getPageNumber()
    if page_num <= 1:
        return
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColorRGB(0.4, 0.4, 0.4)
    canvas.drawCentredString(doc.pagesize[0] / 2.0, 0.45 * 72, f"{page_num}")
    canvas.restoreState()


# ─────────────────────────────────────────────────────────────────────────────
# Public entrypoint
# ─────────────────────────────────────────────────────────────────────────────

def generate_report(
    cfg: AppConfig,
    title: str = None,
    author: str = None,
    out_path=None,
) -> Path:
    """Build the submission PDF report and return its path.

    Parameters
    ----------
    cfg:
        The application config (supplies project title / author defaults).
    title, author:
        Optional overrides for the title page; default to ``cfg.project_title``
        and ``cfg.author``.
    out_path:
        Optional explicit output path. When ``None`` (the default) the report is
        written to ``artifacts/submission/submission-<stamp>/report.pdf``.

    Returns
    -------
    pathlib.Path
        Path to the generated ``report.pdf`` — or, if ``reportlab`` is not
        installed, a Markdown fallback (``report.md``).

    Notes
    -----
    Heavy / optional dependencies (``reportlab``, the chart builders) are
    imported lazily and degrade gracefully so this never crashes the autopilot.
    """
    ensure_dirs()

    # Resolve metadata for the title page.
    title = title or getattr(cfg, "project_title", "Resume Screening & Ranking System")
    author = author or getattr(cfg, "author", "")
    stamp = utc_stamp()
    date_str = stamp[:8]
    date_str = f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:8]}"

    # Resolve the output directory.
    if out_path is not None:
        out_path = Path(out_path)
        out_dir = out_path.parent
    else:
        out_dir = artifacts_dir() / "submission" / f"submission-{stamp}"
        out_path = out_dir / "report.pdf"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Gather the data-driven pieces up front (each degrades to empty/None).
    eval_payload = _latest_eval()
    metrics_table = _metrics_table_data(eval_payload)
    charts = _build_charts()

    docs_dir = _docs_dir()
    available_docs = [
        (fname, sect) for (fname, sect) in _DOC_SECTIONS
        if docs_dir is not None and (docs_dir / fname).exists()
    ]
    if not available_docs:
        logger.warning("No design docs found; the report narrative will be sparse.")

    # ── Try the PDF path. Fall back to Markdown if reportlab is missing. ──
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.units import inch
        from reportlab.platypus import PageBreak, SimpleDocTemplate
    except Exception as exc:
        logger.warning("reportlab not available (%s) — emitting Markdown fallback.", exc)
        return _write_markdown_fallback(
            out_dir, title, author, date_str, available_docs, metrics_table, charts,
        )

    try:
        styles = _make_styles()
        story: List[Any] = []

        # 1) Title page.
        _title_page(story, styles, title, author, date_str,
                    getattr(cfg, "project_title", title))
        story.append(PageBreak())

        # 2) Headline metrics table (if any).
        if metrics_table:
            _metrics_section(story, styles, metrics_table, eval_payload)
        else:
            logger.info("No eval metrics found; omitting metrics table.")

        # 3) Charts (if any).
        if charts:
            _charts_section(story, styles, charts)

        if metrics_table or charts:
            story.append(PageBreak())

        # 4) Narrative sections from the design docs.
        #
        # We avoid a hard page break after every doc (that alone would force
        # ≥10 pages and blow the 10–15 budget). Instead each new section starts
        # with a soft ``CondPageBreak`` — it jumps to a fresh page only when too
        # little vertical space remains — so short docs share pages and the body
        # stays compact.
        from reportlab.lib.units import inch as _inch
        from reportlab.platypus import (CondPageBreak, HRFlowable, KeepTogether,
                                        Paragraph, Spacer)

        for idx, (fname, section_title) in enumerate(available_docs):
            try:
                md_text = (docs_dir / fname).read_text(encoding="utf-8")
            except OSError as exc:
                logger.warning("Could not read %s (%s).", fname, exc)
                continue

            blocks = _parse_markdown(md_text)
            # Drop the doc's leading top-level heading to avoid a duplicate title.
            if blocks and blocks[0].get("type") == "heading" and blocks[0].get("level") == 1:
                blocks = blocks[1:]

            # Section banner (overrides the doc's own H1 title for consistency).
            # Keep the rule + heading together so a section never starts orphaned
            # at the very bottom of a page.
            header_flows: List[Any] = []
            if idx > 0:
                header_flows.append(Spacer(1, 6))
                header_flows.append(HRFlowable(
                    width="100%", thickness=0.6, color="#cccccc",
                    spaceBefore=2, spaceAfter=6,
                ))
            header_flows.append(Paragraph(_escape_xml(section_title), styles["RRH1"]))
            story.append(CondPageBreak(1.6 * _inch))
            story.append(KeepTogether(header_flows))

            for block in blocks:
                story.extend(_block_to_flowables(block, styles))

        # Build the document.
        doc = SimpleDocTemplate(
            str(out_path),
            pagesize=A4,
            title=title,
            author=author,
            leftMargin=0.85 * inch,
            rightMargin=0.85 * inch,
            topMargin=0.8 * inch,
            bottomMargin=0.8 * inch,
        )
        doc.build(story, onFirstPage=_on_page, onLaterPages=_on_page)
        logger.info("Wrote PDF report -> %s", out_path)
        return out_path

    except Exception as exc:
        # Any rendering failure should still leave the autopilot with an artifact.
        logger.warning("PDF rendering failed (%s) — emitting Markdown fallback.", exc)
        return _write_markdown_fallback(
            out_dir, title, author, date_str, available_docs, metrics_table, charts,
        )

"""Auto-generate the ~12-slide PPTX submission deck from artifacts.

This module turns the project's evaluation/analysis artifacts into a self-contained
PowerPoint deck that maps 1:1 onto ``docs/slide_deck_outline.md`` (12 slides:
Title, Business Problem, Proposed Solution, Architecture, Data Overview,
Model & Evaluation Results, Agentic Component, Deployment, Ethics/Privacy/Risks,
Continual Learning & Monitoring, Key Takeaways & Future Work, Q&A).

Design principles
-----------------
* **Lazy, graceful degradation.** ``python-pptx``, ``matplotlib`` and the sibling
  autoreport helpers (:mod:`..autoreport.charts`, :func:`load_all_artifacts`) are all
  imported *inside* functions and wrapped in ``try/except``. A missing optional
  dependency or a not-yet-built sibling module must never crash the autopilot — we
  log a warning and fall back to a partial result (e.g. a Markdown deck when
  ``python-pptx`` is unavailable, or text-only slides when charts are missing).
* **Artifact-driven, privacy-safe.** Slide content is filled from aggregate metrics
  (macro-F1, accuracy, per-class summaries) — never raw resume text. If no eval
  artifact exists we still emit a structurally complete deck with placeholders.
* **Deterministic layout.** We avoid template-specific placeholders and lay text out
  with explicit textboxes so the deck renders identically regardless of the
  python-pptx default template version.

Public API
----------
``generate_slides(cfg, title=None, author=None, out_path=None) -> pathlib.Path``
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..config import AppConfig, artifacts_dir, ensure_dirs
from ..logging_utils import get_logger, utc_stamp

logger = get_logger(__name__)

__all__ = ["generate_slides"]


# ─────────────────────────────────────────────────────────────────────────────
# Static deck content (mirrors docs/slide_deck_outline.md)
# ─────────────────────────────────────────────────────────────────────────────

_FOOTER_AUTHOR = "Quan 23127460"
_PIPELINE_STRIP = "PARSE  ·  CLASSIFY  ·  EXTRACT  ·  RANK  ·  DECIDE"

# Each entry: (slide_title, [bullet, ...], chart_key_or_None)
# ``chart_key`` is a logical name resolved against discovered chart files; ``None``
# means a text-only slide. Bullets are intentionally talk-track length (the outline
# says "do not read bullets verbatim").
_SLIDES: List[Tuple[str, List[str], Optional[str]]] = [
    (
        "Resume Screening & Ranking System",
        [
            "A recruiter-facing NLP engine that ranks N candidates against one job description.",
            "Pipeline spine: Parse -> Classify -> Extract skills -> Rank -> Decide.",
            "Agentic decision layer with a full rule-based fallback — runs on CPU, zero paid API.",
            "NLP in Industry — Final Assignment, Project #2.",
        ],
        None,  # title slide gets the pipeline strip instead of a chart
    ),
    (
        "Business Problem & Motivation",
        [
            "Recruiters manually screen hundreds of resumes per req — slow, inconsistent, costly.",
            "The real bottleneck is ranking N candidates against one JD, not scoring one resume.",
            "Hard NLP: long documents (>512 tokens), skill-synonym mismatch (React vs ReactJS), 24-class imbalance.",
            "Hiring is high-risk under the EU AI Act — fairness, PII handling and human-in-the-loop are first-class.",
        ],
        None,
    ),
    (
        "Proposed NLP Solution",
        [
            "Five-stage spine: parse the file -> classify into 1 of 24 categories -> extract skills -> rank vs JD -> decide.",
            "Trained ML, not rules: transformer classifier + two-stage retrieve-then-rerank + neural skill extractor.",
            "Agentic wrapper: a deterministic state machine acts on the model's own outputs at three decision points.",
            "Headline metric is macro-F1 (datasets are imbalanced); ranking judged by NDCG@10 / MAP / MRR.",
        ],
        None,
    ),
    (
        "System Architecture",
        [
            "A single mutable AgentState (Pydantic) is threaded through every tool and returned as an audit trail.",
            "Two interchangeable orchestrators with identical typed I/O: RuleOrchestrator (default) and LLMOrchestrator.",
            "Matching is two-stage: bge-base + FAISS top-K -> bge-reranker-v2-m3 rerank -> top-10 to the recruiter.",
            "Fused score = 0.5*semantic + 0.4*skill_overlap + 0.1*experience; models loaded once as singletons.",
        ],
        "architecture",
    ),
    (
        "Data Overview",
        [
            "Three pinned, license-checked datasets, none committed to the repo (pulled + split at seed=42).",
            "opensporks/resumes — 2,484 rows, 24 categories (CC0-1.0) for classification.",
            "cnamuangtoun/resume-job-description-fit — 6,241/1,884 (undeclared license -> research-only).",
            "jjzha/skillspan — BIO skill/knowledge spans (CC-BY-4.0); stratified 80/10/10 + 5-fold CV.",
        ],
        None,
    ),
    (
        "Model & Evaluation Results",
        [
            "Classifier: answerdotai/ModernBERT-base (default) -> ModernBERT-large; baselines DeBERTa-v3 + TF-IDF+LogReg floor.",
            "Ranker: bge-base-en-v1.5 bi-encoder + bge-reranker-v2-m3 cross-encoder (CPU-friendly fallbacks).",
            "Training: bf16+tf32, lr 2e-5, 5 epochs + early stopping, class-weighted loss, label smoothing 0.1.",
            "The transformer must beat the TF-IDF floor by a meaningful macro-F1 margin to justify its cost.",
        ],
        "eval_comparison",  # supplemented by an in-slide metrics table
    ),
    (
        "Agentic AI Component",
        [
            "Three decision points act on the model's own intermediate outputs (the core agentic requirement).",
            "Route by category + confidence; decide by score/confidence/gap severity; clarify on uncertainty.",
            "Deterministic, versioned thresholds: not-parsed/low-confidence -> CLARIFY; high+no critical gaps -> SHORTLIST.",
            "Human-in-the-loop by design: assists ranking, never auto-rejects irreversibly; every decision is evidence-cited.",
        ],
        None,
    ),
    (
        "Deployment Overview",
        [
            "FastAPI with 7 endpoints: /health, /parse, /classify, /match, /screen, /batch, /metrics.",
            "Gradio demo (single-screen + batch-rank tabs) mounted in one process via gr.mount_gradio_app.",
            "Docker on HF Spaces, port 7860; models baked in + pinned to revision SHAs; default needs no secrets.",
            "Latency targets (CPU): /screen ~150-350 ms; /match 100 resumes ~2-5 s via one batched encode().",
        ],
        None,
    ),
    (
        "Ethics, Privacy & Risks",
        [
            "Hiring = high-risk under the EU AI Act; fairness is a gating business metric, not an afterthought.",
            "Privacy: Presidio PII redaction, bias-blind scoring (strip name/gender/age/school), consent + retention.",
            "Risks -> mitigations: undeclared license -> research-only; >512-token resumes -> ModernBERT long context.",
            "Guardrail: human-in-the-loop, never hard-code admin creds, every decision reversible and cited.",
        ],
        None,
    ),
    (
        "Continual Learning & Monitoring",
        [
            "Feedback loop: recruiter overrides + confirmed-interview outcomes become labels; track override + REVIEW rates.",
            "Monitoring: /metrics exposes p50/p95 latency, error/request counts; slice by category, length and fit class.",
            "Safe rollout: versioned thresholds (policy@1.1); shadow/canary compare action distributions before promotion.",
            "Error analysis: confusion-matrix-driven inspection, length-stratified error, SHAP, manual CLARIFY audits.",
        ],
        "confusion_matrix",
    ),
    (
        "Key Takeaways & Future Work",
        [
            "Takeaway 1: a recruiter-facing system that ranks (not just scores), beating a TF-IDF floor with trained ML.",
            "Takeaway 2: genuinely agentic — three decision points, deterministic + auditable, CPU default + opt-in LLM brain.",
            "Takeaway 3: ethics built in — bias-blind scoring, PII redaction, human-in-the-loop, adverse-impact auditing.",
            "Future: long-context bi-encoder (bge-m3), ONNX/int8 for CPU latency, ESCO span-linking, clear dataset 1.2 license.",
        ],
        "eval_comparison",
    ),
    (
        "Q&A",
        [
            "Thank you — Le Dinh Minh Quan (23127460), package: resume_screener.",
            "Demo: HF Space (Docker, port 7860) + FastAPI /health, /screen, /match.",
            "Recap: Parse -> classify -> extract -> rank -> decide, agentic and CPU-runnable, macro-F1 headline.",
            "Backup slides: hyperparameter table, confusion matrix, latency breakdown, dataset licenses.",
        ],
        None,
    ),
]


# ─────────────────────────────────────────────────────────────────────────────
# Artifact / chart discovery (all best-effort, never raises)
# ─────────────────────────────────────────────────────────────────────────────

def _load_artifacts(cfg: AppConfig) -> Dict[str, Any]:
    """Load the aggregated artifacts dict via the sibling autoreport loader.

    The canonical loader is :func:`..autoreport.artifact_loader.load_all_artifacts`
    (no arguments). For robustness we also accept a ``load_all_artifacts`` re-export
    on the ``charts`` module (this mirrors how ``report_pdf`` resolves it). Both
    siblings may be built in parallel, so every step is wrapped defensively: any
    failure returns an empty dict and the deck falls back to its static content.
    """
    loader = None
    # Preferred location: the dedicated artifact_loader module.
    try:
        from .artifact_loader import load_all_artifacts as loader  # type: ignore
    except Exception:
        # Fallback: a re-export on the charts module, if present.
        try:
            from . import charts as _charts_mod  # type: ignore

            loader = getattr(_charts_mod, "load_all_artifacts", None)
        except Exception as exc:  # pragma: no cover - sibling may not exist yet
            logger.warning("load_all_artifacts unavailable (%s); using static deck content", exc)
            return {}

    if not callable(loader):
        logger.warning("load_all_artifacts not callable; using static deck content")
        return {}
    try:
        arts = loader()  # canonical signature takes no arguments
        return arts if isinstance(arts, dict) else {}
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("load_all_artifacts failed (%s); using static deck content", exc)
        return {}


def _ensure_charts(cfg: AppConfig, artifacts: Dict[str, Any]) -> Dict[str, Path]:
    """Render figures via ``charts.build_all_charts(artifacts, out_dir)``.

    The sibling ``charts`` module exposes ``build_all_charts(artifacts, out_dir=None)``
    returning a ``{name: png_path}`` map (keys such as ``eval_comparison``,
    ``confusion_matrix``, ``latency``, ``fairness``). We pass the already-loaded
    artifacts dict and a stable output dir under the submission tree, then backfill
    from disk for any pre-existing PNGs. Always returns a dict; missing charts simply
    mean text-only slides.
    """
    produced: Dict[str, Path] = {}
    try:
        from . import charts as charts_mod  # type: ignore
    except Exception as exc:  # pragma: no cover - sibling may not exist yet
        logger.warning("autoreport.charts unavailable (%s); deck will be text-only", exc)
        charts_mod = None  # type: ignore

    if charts_mod is not None:
        out_dir = artifacts_dir() / "submission" / "_figures"
        # Canonical entrypoint first, then a couple of tolerant aliases.
        for fn_name in ("build_all_charts", "generate_all_charts", "build_charts"):
            fn = getattr(charts_mod, fn_name, None)
            if not callable(fn):
                continue
            try:
                # The canonical builder takes (artifacts, out_dir=...).
                result = fn(artifacts, out_dir=out_dir)
            except TypeError:
                # Tolerate an alternative (cfg)-style signature.
                try:
                    result = fn(cfg)
                except Exception as exc:  # pragma: no cover - defensive
                    logger.warning("charts.%s failed (%s)", fn_name, exc)
                    continue
            except Exception as exc:  # pragma: no cover - defensive
                logger.warning("charts.%s failed (%s)", fn_name, exc)
                continue
            produced.update(_coerce_chart_map(result))
            if produced:
                logger.info("charts.%s produced %d figure(s)", fn_name, len(produced))
            break

    # Backfill from disk: scan known artifact roots for PNGs and key them by stem.
    produced.update(_scan_existing_charts(cfg))
    return produced


def _coerce_chart_map(result: Any) -> Dict[str, Path]:
    """Normalise whatever the charts module returned into a name -> Path map."""
    out: Dict[str, Path] = {}
    if result is None:
        return out
    try:
        if isinstance(result, dict):
            for key, val in result.items():
                p = Path(val)
                if p.exists():
                    out[str(key)] = p
        elif isinstance(result, (list, tuple, set)):
            for val in result:
                p = Path(val)
                if p.exists():
                    out[p.stem] = p
        else:  # single path-like
            p = Path(result)
            if p.exists():
                out[p.stem] = p
    except Exception:  # pragma: no cover - defensive
        pass
    return out


def _scan_existing_charts(cfg: AppConfig) -> Dict[str, Path]:
    """Find pre-rendered PNG charts under the submission/figures artifact roots."""
    found: Dict[str, Path] = {}
    roots = [
        artifacts_dir() / "submission",
        artifacts_dir() / "figures",
        artifacts_dir() / "charts",
    ]
    for root in roots:
        if not root.exists():
            continue
        try:
            for png in sorted(root.rglob("*.png")):
                # Newer files win (rglob order is arbitrary across dirs).
                found.setdefault(png.stem, png)
                found[png.stem] = png
        except Exception:  # pragma: no cover - defensive
            continue
    return found


def _resolve_chart(chart_key: Optional[str], charts: Dict[str, Path]) -> Optional[Path]:
    """Fuzzy-match a logical chart key against the discovered chart files."""
    if not chart_key or not charts:
        return None
    # Exact stem match first.
    if chart_key in charts:
        return charts[chart_key]
    # Substring match (e.g. "eval" -> "eval_macro_f1_bar").
    key = chart_key.lower()
    for stem, path in charts.items():
        if key in stem.lower():
            return path
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Metrics extraction for the results table
# ─────────────────────────────────────────────────────────────────────────────

def _extract_eval(cfg: AppConfig, artifacts: Dict[str, Any]) -> Dict[str, Any]:
    """Get the evaluation summary, preferring already-loaded artifacts.

    Order of preference:
      1. ``artifacts['eval']`` if the sibling loader provided it,
      2. the newest ``runs/eval-*/eval.json`` on disk,
      3. ``{}`` (table renders as "n/a").

    We never *run* evaluation here (it is expensive and may need a GPU/model); the
    autopilot is responsible for producing the eval artifact before slide build.
    """
    ev = artifacts.get("eval") if isinstance(artifacts, dict) else None
    if isinstance(ev, dict) and ev:
        return ev

    # Fall back to scanning the runs dir for the freshest eval.json.
    try:
        from ..config import run_dir

        eval_dirs = sorted(run_dir().glob("eval-*"), key=lambda p: p.name, reverse=True)
        for d in eval_dirs:
            f = d / "eval.json"
            if f.exists():
                return json.loads(f.read_text(encoding="utf-8"))
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("Could not load eval.json (%s)", exc)
    return {}


def _results_rows(ev: Dict[str, Any]) -> List[List[str]]:
    """Build the metrics table rows: [Model, Macro-F1, Accuracy]."""
    header = ["Model", "Macro-F1", "Accuracy"]
    rows: List[List[str]] = [header]
    summary = (ev or {}).get("summary") or {}
    # Preserve a sensible order: baseline first, transformer second.
    ordered = []
    for name in ("tfidf_baseline", "transformer"):
        if name in summary:
            ordered.append(name)
    for name in summary:
        if name not in ordered:
            ordered.append(name)

    pretty = {"tfidf_baseline": "TF-IDF + LogReg (floor)", "transformer": "Transformer"}
    for name in ordered:
        m = summary.get(name) or {}
        f1 = m.get("macro_f1")
        acc = m.get("accuracy")
        rows.append([
            pretty.get(name, name),
            f"{f1:.3f}" if isinstance(f1, (int, float)) else "n/a",
            f"{acc:.3f}" if isinstance(acc, (int, float)) else "n/a",
        ])

    lift = (ev or {}).get("transformer_lift_macro_f1")
    if isinstance(lift, (int, float)):
        rows.append(["Transformer lift (macro-F1)", f"{lift:+.3f}", ""])

    if len(rows) == 1:  # only the header
        rows.append(["(no eval artifact found)", "n/a", "n/a"])
    return rows


# ─────────────────────────────────────────────────────────────────────────────
# PPTX rendering
# ─────────────────────────────────────────────────────────────────────────────

def _build_pptx(
    cfg: AppConfig,
    title: str,
    author: str,
    out_path: Path,
    charts: Dict[str, Path],
    ev: Dict[str, Any],
) -> Path:
    """Render the deck with python-pptx. Caller guarantees the import succeeded."""
    from pptx import Presentation
    from pptx.util import Inches, Pt, Emu
    from pptx.dml.color import RGBColor
    from pptx.enum.text import PP_ALIGN, MSO_ANCHOR

    # --- palette (single accent + decision-badge colors from the outline) ---
    NAVY = RGBColor(0x1F, 0x2A, 0x44)
    ACCENT = RGBColor(0x2E, 0x6F, 0xF2)
    GREY = RGBColor(0x5B, 0x61, 0x6B)
    LIGHT = RGBColor(0xF4, 0xF6, 0xFA)
    WHITE = RGBColor(0xFF, 0xFF, 0xFF)

    prs = Presentation()
    prs.slide_width = Inches(13.333)   # 16:9 widescreen
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]       # fully blank layout — we place everything

    sw, sh = prs.slide_width, prs.slide_height
    n_slides = len(_SLIDES)

    def _add_footer(slide, idx: int) -> None:
        box = slide.shapes.add_textbox(Inches(0.4), sh - Inches(0.45), sw - Inches(0.8), Inches(0.35))
        tf = box.text_frame
        tf.word_wrap = False
        p = tf.paragraphs[0]
        p.text = f"Resume Screening & Ranking · {_FOOTER_AUTHOR} · slide {idx}/{n_slides}"
        p.font.size = Pt(9)
        p.font.color.rgb = GREY

    def _accent_bar(slide) -> None:
        bar = slide.shapes.add_textbox(Inches(0), Inches(0), Inches(0.18), sh)
        bar.fill.solid() if hasattr(bar, "fill") else None  # textboxes have no fill; use a rectangle instead
        # Use an explicit rectangle for a reliable colored spine.
        from pptx.enum.shapes import MSO_SHAPE
        rect = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(0.16), sh)
        rect.fill.solid()
        rect.fill.fore_color.rgb = ACCENT
        rect.line.fill.background()
        # Remove the placeholder textbox we created first.
        sp = bar._element
        sp.getparent().remove(sp)

    def _title_slide() -> None:
        slide = prs.slides.add_slide(blank)
        # full-bleed navy background
        from pptx.enum.shapes import MSO_SHAPE
        bg = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, sw, sh)
        bg.fill.solid()
        bg.fill.fore_color.rgb = NAVY
        bg.line.fill.background()
        bg.shadow.inherit = False

        tbox = slide.shapes.add_textbox(Inches(0.9), Inches(2.1), sw - Inches(1.8), Inches(1.6))
        tf = tbox.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.text = title
        p.font.size = Pt(40)
        p.font.bold = True
        p.font.color.rgb = WHITE
        p.alignment = PP_ALIGN.CENTER

        sub = slide.shapes.add_textbox(Inches(0.9), Inches(3.7), sw - Inches(1.8), Inches(0.8))
        sp = sub.text_frame.paragraphs[0]
        sp.text = f"{author}  ·  NLP in Industry — Final Assignment, Project #2"
        sp.font.size = Pt(16)
        sp.font.color.rgb = RGBColor(0xC8, 0xD2, 0xE6)
        sp.alignment = PP_ALIGN.CENTER

        # Pipeline chip strip
        strip = slide.shapes.add_textbox(Inches(0.9), Inches(4.7), sw - Inches(1.8), Inches(0.6))
        stp = strip.text_frame.paragraphs[0]
        stp.text = _PIPELINE_STRIP
        stp.font.size = Pt(18)
        stp.font.bold = True
        stp.font.color.rgb = ACCENT
        stp.alignment = PP_ALIGN.CENTER
        _add_footer(slide, 1)

    def _content_slide(idx: int, heading: str, bullets: List[str],
                       chart_path: Optional[Path], table_rows: Optional[List[List[str]]]) -> None:
        slide = prs.slides.add_slide(blank)
        _accent_bar(slide)

        # Heading
        htb = slide.shapes.add_textbox(Inches(0.5), Inches(0.35), sw - Inches(1.0), Inches(0.9))
        hp = htb.text_frame.paragraphs[0]
        hp.text = heading
        hp.font.size = Pt(28)
        hp.font.bold = True
        hp.font.color.rgb = NAVY

        # Decide column geometry: if there is a chart/table, bullets take the left half.
        has_visual = chart_path is not None or table_rows is not None
        body_w = Inches(6.0) if has_visual else (sw - Inches(1.2))
        body = slide.shapes.add_textbox(Inches(0.6), Inches(1.5), body_w, sh - Inches(2.3))
        tf = body.text_frame
        tf.word_wrap = True
        for i, b in enumerate(bullets):
            para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            para.text = "•  " + b
            para.font.size = Pt(15)
            para.font.color.rgb = RGBColor(0x22, 0x28, 0x33)
            para.space_after = Pt(10)

        # Right column visual(s)
        right_x = Inches(6.9)
        right_w = sw - right_x - Inches(0.5)
        cursor_y = Inches(1.5)

        if table_rows is not None:
            cursor_y = _add_table(slide, table_rows, right_x, cursor_y, right_w)

        if chart_path is not None:
            try:
                # Keep the picture inside the right column, below any table.
                avail_h = sh - cursor_y - Inches(0.7)
                pic = slide.shapes.add_picture(str(chart_path), right_x, cursor_y, width=right_w)
                if pic.height > avail_h:  # too tall -> rescale by height
                    scale = avail_h / pic.height
                    pic.height = int(pic.height * scale)
                    pic.width = int(pic.width * scale)
            except Exception as exc:  # pragma: no cover - corrupt/missing image
                logger.warning("Could not embed chart %s (%s)", chart_path, exc)

        _add_footer(slide, idx)

    def _add_table(slide, rows: List[List[str]], x, y, w):
        """Render a small metrics table; returns the y-cursor below it."""
        n_rows = len(rows)
        n_cols = max(len(r) for r in rows)
        row_h = Inches(0.34)
        height = row_h * n_rows
        gtable = slide.shapes.add_table(n_rows, n_cols, x, y, w, height).table
        for r, row in enumerate(rows):
            for c in range(n_cols):
                cell = gtable.cell(r, c)
                cell.text = row[c] if c < len(row) else ""
                para = cell.text_frame.paragraphs[0]
                para.font.size = Pt(11)
                if r == 0:
                    para.font.bold = True
                    para.font.color.rgb = WHITE
                    cell.fill.solid()
                    cell.fill.fore_color.rgb = ACCENT
                else:
                    cell.fill.solid()
                    cell.fill.fore_color.rgb = LIGHT if r % 2 else WHITE
                    para.font.color.rgb = RGBColor(0x22, 0x28, 0x33)
        return y + height + Inches(0.25)

    # --- assemble the deck ---
    table_for_results = _results_rows(ev)
    for i, (heading, bullets, chart_key) in enumerate(_SLIDES):
        idx = i + 1
        if i == 0:
            _title_slide()
            continue
        chart_path = _resolve_chart(chart_key, charts)
        # Only the results slide gets the metrics table.
        rows = table_for_results if heading.startswith("Model & Evaluation") else None
        _content_slide(idx, heading, bullets, chart_path, rows)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(out_path))
    logger.info("Wrote slide deck (%d slides) -> %s", len(_SLIDES), out_path)
    return out_path


# ─────────────────────────────────────────────────────────────────────────────
# Markdown fallback (when python-pptx is unavailable)
# ─────────────────────────────────────────────────────────────────────────────

def _build_markdown_fallback(
    title: str,
    author: str,
    out_path: Path,
    charts: Dict[str, Path],
    ev: Dict[str, Any],
) -> Path:
    """Emit a Markdown deck so the autopilot still produces a usable artifact."""
    md_path = out_path.with_suffix(".md")
    lines: List[str] = [
        f"# {title}",
        "",
        f"_{author} · NLP in Industry — Final Assignment, Project #2_",
        "",
        "> python-pptx is not installed — this Markdown deck is the fallback.",
        "",
        f"`{_PIPELINE_STRIP}`",
        "",
    ]
    table_rows = _results_rows(ev)
    for i, (heading, bullets, chart_key) in enumerate(_SLIDES):
        idx = i + 1
        lines.append(f"## Slide {idx} — {heading}")
        lines.append("")
        for b in bullets:
            lines.append(f"- {b}")
        lines.append("")
        if heading.startswith("Model & Evaluation"):
            # markdown table
            lines.append("| " + " | ".join(table_rows[0]) + " |")
            lines.append("| " + " | ".join(["---"] * len(table_rows[0])) + " |")
            for row in table_rows[1:]:
                padded = row + [""] * (len(table_rows[0]) - len(row))
                lines.append("| " + " | ".join(padded) + " |")
            lines.append("")
        chart_path = _resolve_chart(chart_key, charts)
        if chart_path is not None:
            lines.append(f"![{chart_key}]({chart_path.as_posix()})")
            lines.append("")
        lines.append("---")
        lines.append("")

    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text("\n".join(lines), encoding="utf-8")
    logger.warning("python-pptx unavailable; wrote Markdown deck fallback -> %s", md_path)
    return md_path


# ─────────────────────────────────────────────────────────────────────────────
# Public entrypoint
# ─────────────────────────────────────────────────────────────────────────────

def generate_slides(
    cfg: AppConfig,
    title: str = None,
    author: str = None,
    out_path=None,
) -> Path:
    """Build the ~12-slide submission PPTX from project artifacts.

    Parameters
    ----------
    cfg :
        The loaded :class:`AppConfig`. Supplies the project title/author defaults
        and is forwarded to the sibling chart/artifact helpers.
    title, author :
        Optional overrides for the title card. Default to ``cfg.project_title`` /
        ``cfg.author``.
    out_path :
        Optional explicit output path. Defaults to
        ``artifacts_dir()/submission/submission-<stamp>/slides.pptx``.

    Returns
    -------
    pathlib.Path
        Path to the written ``.pptx`` — or, if ``python-pptx`` is unavailable, the
        ``.md`` fallback. The function never raises on a missing optional dependency
        or a not-yet-built sibling module; it degrades to a partial deck instead.
    """
    ensure_dirs()
    title = title or getattr(cfg, "project_title", "Resume Screening & Ranking System")
    author = author or getattr(cfg, "author", "Le Dinh Minh Quan")

    # Resolve the output path (default: submission-<stamp>/slides.pptx).
    if out_path is None:
        out_path = artifacts_dir() / "submission" / f"submission-{utc_stamp()}" / "slides.pptx"
    out_path = Path(out_path)

    # Best-effort artifact + chart discovery (never raises).
    artifacts = _load_artifacts(cfg)
    charts = _ensure_charts(cfg, artifacts)
    ev = _extract_eval(cfg, artifacts)
    logger.info(
        "Building slides: %d chart(s) available, eval summary present=%s",
        len(charts), bool(ev.get("summary") if isinstance(ev, dict) else False),
    )

    # Try the real PPTX path; fall back to Markdown if python-pptx is missing.
    try:
        import pptx  # noqa: F401  (presence check before the heavy build)
    except Exception as exc:
        logger.warning("python-pptx not importable (%s); writing Markdown deck instead", exc)
        return _build_markdown_fallback(title, author, out_path, charts, ev)

    try:
        return _build_pptx(cfg, title, author, out_path, charts, ev)
    except Exception as exc:
        # Any unexpected rendering error must not crash the autopilot — degrade.
        logger.warning("PPTX build failed (%s); writing Markdown deck instead", exc, exc_info=True)
        return _build_markdown_fallback(title, author, out_path, charts, ev)

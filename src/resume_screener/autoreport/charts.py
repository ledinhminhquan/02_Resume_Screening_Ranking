"""Matplotlib chart builders for the auto-generated report and slide deck.

This module turns the aggregated ``artifacts`` dict (assembled by the autopilot
from eval / benchmark / fairness runs) into a handful of publication-quality
PNG figures that the PDF report and PPTX deck embed.

Design contract
---------------
* **Lazy + headless.** ``matplotlib`` is imported *inside* each function and the
  non-interactive ``Agg`` backend is forced before ``pyplot`` is touched, so the
  package never requires a display and never pays the import cost unless a chart
  is actually requested.
* **Never crash the autopilot.** Every builder is wrapped in a broad
  ``try/except``; on *any* failure (missing optional dependency, malformed or
  absent artifact, write error) it logs a warning and returns ``None`` instead of
  raising. ``build_all_charts`` therefore always returns a (possibly partial)
  dict and a single broken chart never aborts report generation.
* **Privacy.** Charts are built purely from aggregate metrics / labels. No raw
  resume text is read or written here.
* **No seaborn.** Plain matplotlib only, with a consistent house style.

Artifact shapes consumed (all optional / probed defensively)
------------------------------------------------------------
* ``artifacts['eval']['summary']`` -> ``{model_name: {macro_f1, accuracy}}``
  (exactly the ``evaluate()`` summary block).
* ``artifacts['eval']['models']['transformer']`` -> ``{confusion_matrix, labels, ...}``
  for the confusion-matrix heatmap (falls back to the baseline model).
* latency metrics under ``artifacts['benchmark'|'latency'|'serving']`` with
  per-percentile values ``p50/p95/p99`` (in milliseconds).
* fairness selection rates under ``artifacts['fairness'][...]`` as a mapping of
  ``slice_name -> selection_rate`` (0..1).

Because the sibling modules that populate these keys may evolve, each builder
*probes* a few plausible locations and shapes rather than assuming one rigid
schema; anything it cannot interpret yields ``None``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..config import artifacts_dir
from ..logging_utils import get_logger

logger = get_logger(__name__)

__all__ = [
    "eval_comparison_chart",
    "confusion_matrix_chart",
    "latency_chart",
    "fairness_chart",
    "build_all_charts",
]

# ─────────────────────────────────────────────────────────────────────────────
# House style / shared helpers
# ─────────────────────────────────────────────────────────────────────────────

# A small, colour-blind-friendly palette (Okabe–Ito derived). Used cyclically.
_PALETTE = [
    "#0072B2",  # blue
    "#E69F00",  # orange
    "#009E73",  # green
    "#D55E00",  # vermilion
    "#CC79A7",  # purple
    "#56B4E9",  # sky blue
    "#F0E442",  # yellow
    "#999999",  # grey
]
_DPI = 150
_FIG_FACECOLOR = "white"


def _default_out_dir(out_dir: Optional[Path]) -> Path:
    """Resolve and create the figure output directory.

    Defaults to ``artifacts_dir()/submission/_figures``. Always ``mkdir -p`` so
    callers never have to pre-create it.
    """
    target = Path(out_dir) if out_dir is not None else (artifacts_dir() / "submission" / "_figures")
    target.mkdir(parents=True, exist_ok=True)
    return target


def _setup_matplotlib():
    """Import matplotlib with the Agg backend forced; return the ``pyplot`` module.

    Imported lazily so a missing matplotlib (an *optional* dependency) degrades to
    a logged warning + ``None`` rather than an import-time crash of the package.
    Returns ``None`` if matplotlib is unavailable.
    """
    try:
        import matplotlib  # noqa: WPS433 (intentional lazy import)

        # Must select the headless backend *before* importing pyplot.
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # noqa: WPS433

        return plt
    except Exception as exc:  # pragma: no cover - environment dependent
        logger.warning("matplotlib unavailable; skipping chart (%s).", exc)
        return None


def _save(fig, plt, path: Path) -> Optional[str]:
    """Persist ``fig`` to ``path`` as a tight PNG and close it; return the path str.

    Closing the figure in a ``finally`` guarantees we never leak figure handles
    even if saving raises.
    """
    try:
        fig.savefig(
            path,
            dpi=_DPI,
            bbox_inches="tight",
            facecolor=_FIG_FACECOLOR,
        )
        logger.info("Chart written -> %s", path)
        return str(path)
    except Exception as exc:
        logger.warning("Failed to save chart %s (%s).", path, exc)
        return None
    finally:
        try:
            plt.close(fig)
        except Exception:  # pragma: no cover - defensive
            pass


def _as_float(value: Any) -> Optional[float]:
    """Best-effort numeric coercion; ``None`` if not a finite number."""
    try:
        import math

        f = float(value)
        return f if math.isfinite(f) else None
    except Exception:
        return None


def _first_dict(*candidates: Any) -> Optional[Dict[str, Any]]:
    """Return the first argument that is a non-empty dict, else ``None``."""
    for cand in candidates:
        if isinstance(cand, dict) and cand:
            return cand
    return None


def _get(d: Any, *keys: str) -> Any:
    """Nested ``dict.get`` walk; returns ``None`` on any missing/non-dict hop."""
    cur = d
    for key in keys:
        if not isinstance(cur, dict):
            return None
        cur = cur.get(key)
    return cur


# ─────────────────────────────────────────────────────────────────────────────
# 1. Baseline vs transformer comparison (macro-F1 + accuracy)
# ─────────────────────────────────────────────────────────────────────────────

def eval_comparison_chart(artifacts: Dict[str, Any], out_dir: Optional[Path] = None) -> Optional[str]:
    """Grouped bar chart of macro-F1 and accuracy per model.

    Reads ``artifacts['eval']['summary']`` (``{model: {macro_f1, accuracy}}``),
    the exact summary block produced by ``training.evaluate.evaluate``. This is the
    headline *baseline-vs-tuned* evidence figure.

    Returns the saved PNG path, or ``None`` if matplotlib is missing or the
    summary is absent/empty.
    """
    plt = _setup_matplotlib()
    if plt is None:
        return None
    try:
        summary = _first_dict(_get(artifacts, "eval", "summary"))
        if not summary:
            logger.warning("eval_comparison_chart: no artifacts['eval']['summary']; skipping.")
            return None

        # Keep a stable, readable order: baseline first if present, then the rest.
        models = list(summary.keys())
        models.sort(key=lambda m: (0 if "baseline" in m.lower() else 1, m))

        macro = [_as_float(_get(summary, m, "macro_f1")) or 0.0 for m in models]
        acc = [_as_float(_get(summary, m, "accuracy")) or 0.0 for m in models]

        import numpy as np

        x = np.arange(len(models))
        width = 0.38

        fig, ax = plt.subplots(figsize=(max(5.0, 1.8 * len(models) + 2.0), 4.2))
        bars_f1 = ax.bar(x - width / 2, macro, width, label="Macro-F1", color=_PALETTE[0])
        bars_acc = ax.bar(x + width / 2, acc, width, label="Accuracy", color=_PALETTE[1])

        ax.set_ylabel("Score")
        ax.set_title("Classifier comparison — macro-F1 vs accuracy")
        ax.set_xticks(x)
        ax.set_xticklabels([_pretty_model(m) for m in models])
        ax.set_ylim(0.0, 1.05)
        ax.legend(frameon=False, loc="lower right")
        ax.grid(axis="y", linestyle=":", alpha=0.4)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        # Annotate each bar with its value for at-a-glance reading.
        for bars in (bars_f1, bars_acc):
            for rect in bars:
                h = rect.get_height()
                ax.annotate(
                    f"{h:.3f}",
                    xy=(rect.get_x() + rect.get_width() / 2, h),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )

        fig.tight_layout()
        out = _default_out_dir(out_dir) / "eval_comparison.png"
        return _save(fig, plt, out)
    except Exception as exc:
        logger.warning("eval_comparison_chart failed (%s).", exc)
        return None


def _pretty_model(name: str) -> str:
    """Human-friendly axis label for a model key."""
    mapping = {
        "tfidf_baseline": "TF-IDF\nbaseline",
        "transformer": "Transformer",
    }
    return mapping.get(name, name.replace("_", "\n"))


# ─────────────────────────────────────────────────────────────────────────────
# 2. Confusion matrix heatmap (transformer, top-15 classes by support)
# ─────────────────────────────────────────────────────────────────────────────

def confusion_matrix_chart(artifacts: Dict[str, Any], out_dir: Optional[Path] = None) -> Optional[str]:
    """Heatmap of the transformer confusion matrix (top-15 classes by support).

    Reads ``artifacts['eval']['models']['transformer']`` for ``confusion_matrix``
    (list[list[int]]) + ``labels`` (list[str]). Falls back to the baseline model
    if the transformer block is absent. With many classes (the dataset has ~24),
    the full matrix is illegible at slide size, so we keep the 15 classes with the
    largest true support (row sums) for both axes.

    Returns the saved PNG path, or ``None`` on missing data / matplotlib.
    """
    plt = _setup_matplotlib()
    if plt is None:
        return None
    try:
        models = _first_dict(_get(artifacts, "eval", "models")) or {}
        block = models.get("transformer") or models.get("tfidf_baseline")
        if not isinstance(block, dict):
            logger.warning("confusion_matrix_chart: no model block with a confusion matrix; skipping.")
            return None

        cm_raw = block.get("confusion_matrix")
        labels = block.get("labels")
        cm, labels = _coerce_confusion(cm_raw, labels)
        if cm is None:
            logger.warning("confusion_matrix_chart: confusion matrix malformed/absent; skipping.")
            return None

        import numpy as np

        # Select top-15 classes by true support (row sums) to keep it readable.
        top_n = 15
        support = cm.sum(axis=1)
        if cm.shape[0] > top_n:
            keep = np.argsort(support)[::-1][:top_n]
            keep = np.sort(keep)  # preserve original label ordering for readability
            cm = cm[np.ix_(keep, keep)]
            labels = [labels[i] for i in keep]

        # Row-normalise to a 0..1 recall view (robust to class imbalance).
        with np.errstate(invalid="ignore", divide="ignore"):
            row_sums = cm.sum(axis=1, keepdims=True)
            norm = np.where(row_sums > 0, cm / row_sums, 0.0)

        n = len(labels)
        fig, ax = plt.subplots(figsize=(max(6.0, 0.55 * n + 2.0), max(5.0, 0.5 * n + 1.5)))
        im = ax.imshow(norm, cmap="Blues", vmin=0.0, vmax=1.0, aspect="auto")

        ax.set_xticks(np.arange(n))
        ax.set_yticks(np.arange(n))
        ax.set_xticklabels([_short_label(l) for l in labels], rotation=45, ha="right", fontsize=7)
        ax.set_yticklabels([_short_label(l) for l in labels], fontsize=7)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        title_n = "top-15 classes" if n == top_n else f"{n} classes"
        ax.set_title(f"Confusion matrix ({title_n}, row-normalised)")

        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("Recall (row-normalised)", fontsize=8)

        # Annotate cells only when the matrix is small enough to stay legible.
        if n <= 15:
            thresh = 0.5
            for i in range(n):
                for j in range(n):
                    val = norm[i, j]
                    if val <= 0:
                        continue
                    ax.text(
                        j,
                        i,
                        f"{val:.2f}",
                        ha="center",
                        va="center",
                        fontsize=6,
                        color="white" if val > thresh else "#222222",
                    )

        fig.tight_layout()
        out = _default_out_dir(out_dir) / "confusion_matrix.png"
        return _save(fig, plt, out)
    except Exception as exc:
        logger.warning("confusion_matrix_chart failed (%s).", exc)
        return None


def _coerce_confusion(cm_raw: Any, labels: Any) -> Tuple[Optional[Any], List[str]]:
    """Validate + coerce a confusion matrix into a square numpy array + labels.

    Returns ``(ndarray, labels)`` or ``(None, [])`` if the input is unusable.
    """
    try:
        import numpy as np

        if cm_raw is None:
            return None, []
        cm = np.asarray(cm_raw, dtype=float)
        if cm.ndim != 2 or cm.shape[0] == 0 or cm.shape[0] != cm.shape[1]:
            return None, []

        n = cm.shape[0]
        if isinstance(labels, (list, tuple)) and len(labels) == n:
            labels = [str(x) for x in labels]
        else:
            labels = [str(i) for i in range(n)]
        return cm, labels
    except Exception:
        return None, []


def _short_label(label: str, max_len: int = 18) -> str:
    """Trim long class labels so axis ticks stay readable."""
    s = str(label)
    return s if len(s) <= max_len else s[: max_len - 1] + "…"


# ─────────────────────────────────────────────────────────────────────────────
# 3. Latency percentiles (p50 / p95 / p99)
# ─────────────────────────────────────────────────────────────────────────────

# Plausible locations for the latency benchmark block, probed in order.
_LATENCY_PARENTS = ("benchmark", "latency", "serving", "performance", "perf")
# Plausible per-percentile keys, lower-cased.
_PCTL_KEYS = {
    "p50": ("p50", "p50_ms", "median", "median_ms", "latency_p50_ms", "p50_latency_ms"),
    "p95": ("p95", "p95_ms", "latency_p95_ms", "p95_latency_ms"),
    "p99": ("p99", "p99_ms", "latency_p99_ms", "p99_latency_ms"),
}


def latency_chart(artifacts: Dict[str, Any], out_dir: Optional[Path] = None) -> Optional[str]:
    """Bar chart of p50 / p95 / p99 latency (milliseconds).

    Probes a few plausible artifact locations for a latency block and extracts the
    three percentiles. If only some percentiles are present, it plots whatever it
    found; if none are found it returns ``None``.

    Returns the saved PNG path, or ``None`` on missing data / matplotlib.
    """
    plt = _setup_matplotlib()
    if plt is None:
        return None
    try:
        pct = _extract_latency(artifacts)
        if not pct:
            logger.warning("latency_chart: no p50/p95/p99 latency metrics found; skipping.")
            return None

        order = [k for k in ("p50", "p95", "p99") if k in pct]
        values = [pct[k] for k in order]
        colors = [_PALETTE[i % len(_PALETTE)] for i in range(len(order))]

        fig, ax = plt.subplots(figsize=(5.2, 4.0))
        bars = ax.bar([k.upper() for k in order], values, color=colors, width=0.6)

        ax.set_ylabel("Latency (ms)")
        ax.set_title("Inference latency percentiles")
        ax.grid(axis="y", linestyle=":", alpha=0.4)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        # Headroom above the tallest bar for the value annotation.
        ax.set_ylim(0, max(values) * 1.18 if values else 1)

        for rect, val in zip(bars, values):
            ax.annotate(
                f"{val:.0f} ms",
                xy=(rect.get_x() + rect.get_width() / 2, rect.get_height()),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
            )

        fig.tight_layout()
        out = _default_out_dir(out_dir) / "latency.png"
        return _save(fig, plt, out)
    except Exception as exc:
        logger.warning("latency_chart failed (%s).", exc)
        return None


def _extract_latency(artifacts: Dict[str, Any]) -> Dict[str, float]:
    """Find p50/p95/p99 latency values from any plausible artifact location.

    Searches, in order: each parent in ``_LATENCY_PARENTS`` (and a nested
    ``latency`` / ``percentiles`` sub-dict within it), then the top-level dict.
    The first source that yields *any* percentile wins.
    """
    sources: List[Dict[str, Any]] = []
    for parent in _LATENCY_PARENTS:
        node = _get(artifacts, parent)
        if isinstance(node, dict):
            # Direct block, plus common nested sub-blocks.
            sources.append(node)
            for sub in ("latency", "percentiles", "latency_ms", "summary"):
                child = node.get(sub)
                if isinstance(child, dict):
                    sources.append(child)
    if isinstance(artifacts, dict):
        sources.append(artifacts)

    for src in sources:
        found: Dict[str, float] = {}
        # Case-insensitive lookup over the source's keys.
        lower = {str(k).lower(): v for k, v in src.items()}
        for canonical, aliases in _PCTL_KEYS.items():
            for alias in aliases:
                if alias in lower:
                    val = _as_float(lower[alias])
                    if val is not None:
                        found[canonical] = val
                        break
        if found:
            return found
    return {}


# ─────────────────────────────────────────────────────────────────────────────
# 4. Fairness selection rates per slice
# ─────────────────────────────────────────────────────────────────────────────

_FAIRNESS_PARENTS = ("fairness", "bias", "adverse_impact")


def fairness_chart(artifacts: Dict[str, Any], out_dir: Optional[Path] = None) -> Optional[str]:
    """Bar chart of SHORTLIST selection rate per (synthetic) slice.

    Reads a ``slice -> selection_rate`` mapping from the fairness artifact and
    draws one bar per slice, with a reference line at the max rate (the AIR
    reference group) so the 4/5ths gap is visible. Selection rates are expected on
    a 0..1 scale.

    Returns the saved PNG path, or ``None`` on missing data / matplotlib.
    """
    plt = _setup_matplotlib()
    if plt is None:
        return None
    try:
        rates = _extract_selection_rates(artifacts)
        if not rates:
            logger.warning("fairness_chart: no per-slice selection rates found; skipping.")
            return None

        # Stable order: highest selection rate first (reference group on the left).
        items = sorted(rates.items(), key=lambda kv: kv[1], reverse=True)
        slices = [k for k, _ in items]
        values = [v for _, v in items]
        ref = max(values) if values else 0.0

        fig, ax = plt.subplots(figsize=(max(5.2, 0.9 * len(slices) + 2.0), 4.2))
        colors = [_PALETTE[i % len(_PALETTE)] for i in range(len(slices))]
        bars = ax.bar(range(len(slices)), values, color=colors, width=0.62)

        ax.set_ylabel("SHORTLIST selection rate")
        ax.set_title("Fairness — selection rate per slice")
        ax.set_xticks(range(len(slices)))
        ax.set_xticklabels([_short_label(s, 14) for s in slices], rotation=30, ha="right", fontsize=8)
        ax.set_ylim(0, max(values) * 1.2 if values else 1)
        ax.grid(axis="y", linestyle=":", alpha=0.4)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        # 4/5ths-rule reference: 0.8 * the best group's rate. Bars below this line
        # fail the adverse-impact threshold.
        if ref > 0:
            ax.axhline(0.8 * ref, color=_PALETTE[3], linestyle="--", linewidth=1.2,
                       label="4/5ths threshold (0.8 × max)")
            ax.legend(frameon=False, fontsize=8, loc="upper right")

        for rect, val in zip(bars, values):
            ax.annotate(
                f"{val:.3f}",
                xy=(rect.get_x() + rect.get_width() / 2, rect.get_height()),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

        fig.tight_layout()
        out = _default_out_dir(out_dir) / "fairness.png"
        return _save(fig, plt, out)
    except Exception as exc:
        logger.warning("fairness_chart failed (%s).", exc)
        return None


def _extract_selection_rates(artifacts: Dict[str, Any]) -> Dict[str, float]:
    """Find a ``slice -> selection_rate`` mapping from the fairness artifact.

    Handles two common shapes:
      1. A flat mapping ``{slice: rate}``.
      2. A list/dict of per-slice records each carrying a ``selection_rate`` (or
         ``sr`` / ``shortlist_rate``) and a name (``slice`` / ``group`` / ``name``).
    """
    rate_keys = ("selection_rate", "shortlist_rate", "sr", "rate")
    name_keys = ("slice", "group", "name", "label")

    def _record_rate(rec: Dict[str, Any]) -> Optional[float]:
        lower = {str(k).lower(): v for k, v in rec.items()}
        for rk in rate_keys:
            if rk in lower:
                return _as_float(lower[rk])
        return None

    def _record_name(rec: Dict[str, Any], fallback: str) -> str:
        lower = {str(k).lower(): v for k, v in rec.items()}
        for nk in name_keys:
            if nk in lower and lower[nk] not in (None, ""):
                return str(lower[nk])
        return fallback

    for parent in _FAIRNESS_PARENTS:
        node = _get(artifacts, parent)
        if node is None:
            continue

        # Drill into likely sub-containers holding the per-slice data.
        candidates: List[Any] = [node]
        if isinstance(node, dict):
            for sub in ("selection_rates", "slices", "groups", "per_slice", "parity"):
                if sub in node:
                    candidates.append(node[sub])

        for cand in candidates:
            result: Dict[str, float] = {}
            if isinstance(cand, dict):
                for key, val in cand.items():
                    if isinstance(val, dict):
                        r = _record_rate(val)
                        if r is not None:
                            result[_record_name(val, str(key))] = r
                    else:
                        f = _as_float(val)
                        if f is not None:
                            result[str(key)] = f
            elif isinstance(cand, (list, tuple)):
                for idx, rec in enumerate(cand):
                    if isinstance(rec, dict):
                        r = _record_rate(rec)
                        if r is not None:
                            result[_record_name(rec, f"slice_{idx}")] = r
            if result:
                return result
    return {}


# ─────────────────────────────────────────────────────────────────────────────
# Orchestrator
# ─────────────────────────────────────────────────────────────────────────────

def build_all_charts(artifacts: Dict[str, Any], out_dir: Optional[Path] = None) -> Dict[str, str]:
    """Build every available chart and return a ``{name: png_path}`` map.

    Each builder is independent and self-guarding: a failure (or absent artifact)
    simply omits that entry, so the returned dict may be partial — or empty if the
    environment lacks matplotlib entirely. Never raises.
    """
    target = _default_out_dir(out_dir)
    artifacts = artifacts if isinstance(artifacts, dict) else {}

    builders = {
        "eval_comparison": eval_comparison_chart,
        "confusion_matrix": confusion_matrix_chart,
        "latency": latency_chart,
        "fairness": fairness_chart,
    }

    charts: Dict[str, str] = {}
    for name, builder in builders.items():
        try:
            path = builder(artifacts, out_dir=target)
        except Exception as exc:  # pragma: no cover - builders already guard
            logger.warning("build_all_charts: %s builder raised (%s).", name, exc)
            path = None
        if path:
            charts[name] = path

    logger.info("build_all_charts produced %d/%d charts -> %s",
                len(charts), len(builders), target)
    return charts

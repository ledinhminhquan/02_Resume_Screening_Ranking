"""Production monitoring + data/prediction drift reports.

This module turns the append-only prediction log (the JSONL file the
:class:`ScreeningAgent` writes after every ``/screen`` call, see
``cfg.serving.prediction_log_path``) into two operational artifacts:

* :func:`monitoring_report` — a point-in-time **health snapshot** of the
  deployed system: how many predictions were served, the action mix
  (shortlist / review / reject / clarify), the category distribution, the
  human-in-the-loop REVIEW rate, and confidence / match-score summary
  statistics (mean and p95). This is the dashboard you watch day to day.

* :func:`drift_report` — a **drift detector** that compares a *reference*
  window (e.g. the training-time / launch-week distribution) against a
  *current* window and quantifies how far the category mix has moved using
  the Population Stability Index (PSI) plus KL / Jensen-Shannon divergence.
  PSI > 0.2 is flagged as significant drift (the industry rule of thumb).

Design notes
------------
* Each prediction log line is a JSON object written by the agent's
  ``_finish`` step with (at least) the keys::

      ts, event, resume_id, action, category, category_conf,
      match_score, overall_confidence, route, n_gaps

  ``action`` is logged as ``str(Action.SHORTLIST)`` which renders as
  ``"Action.SHORTLIST"`` on modern Python, so we normalise it back to the
  canonical lower-case action name (``shortlist`` / ``review`` / ``reject`` /
  ``clarify``).
* **Privacy**: we only ever read aggregate signals (labels, scores). Raw
  resume text is never present in this log and never written to the report.
* **Robustness**: a missing or empty log returns ``{'note': 'no logs'}``
  instead of raising. ``numpy`` is imported lazily and the maths degrades to
  a pure-Python fallback so a missing optional dependency never crashes the
  autopilot.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..config import AppConfig, run_dir
from ..logging_utils import get_logger, utc_now_iso, utc_stamp

logger = get_logger(__name__)

__all__ = ["monitoring_report", "drift_report"]


# ─────────────────────────────────────────────────────────────────────────────
# Canonical action vocabulary (mirrors agent.state.Action)
# ─────────────────────────────────────────────────────────────────────────────

# Canonical action buckets surfaced in the report. ``clarify`` is the short
# alias for the agent's ``needs_clarification`` terminal action.
_ACTIONS = ("shortlist", "review", "reject", "clarify")

# Map every string form an ``action`` field might take in the log onto one of
# the canonical buckets above. We accept the enum value, the ``Action.NAME``
# repr, the bare member name and a few friendly synonyms so the report is
# resilient to logger changes across Python versions.
_ACTION_ALIASES: Dict[str, str] = {
    "shortlist": "shortlist",
    "action.shortlist": "shortlist",
    "review": "review",
    "action.review": "review",
    "reject": "reject",
    "action.reject": "reject",
    "clarify": "clarify",
    "needs_clarification": "clarify",
    "action.clarify": "clarify",
    "needs clarification": "clarify",
}


def _normalize_action(raw: Any) -> Optional[str]:
    """Map a logged ``action`` value to one of :data:`_ACTIONS` (or ``None``)."""
    if raw is None:
        return None
    s = str(raw).strip()
    if not s:
        return None
    key = s.lower()
    if key in _ACTION_ALIASES:
        return _ACTION_ALIASES[key]
    # Handle bare or dotted enum names like "Action.SHORTLIST" / "SHORTLIST".
    tail = key.split(".")[-1]
    if tail in _ACTION_ALIASES:
        return _ACTION_ALIASES[tail]
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Log reading
# ─────────────────────────────────────────────────────────────────────────────

def _resolve_log_path(cfg: AppConfig, log_path: Optional[str]) -> Path:
    """Pick the explicit ``log_path`` or fall back to the configured one."""
    if log_path:
        return Path(log_path)
    return Path(cfg.serving.prediction_log_path)


def _read_records(path: Path) -> List[Dict[str, Any]]:
    """Read a JSONL prediction log, skipping blank / malformed lines.

    Returns an empty list if the file is missing. Never raises on a bad line —
    monitoring of a noisy log should degrade, not crash.
    """
    if not path.exists() or not path.is_file():
        logger.info("prediction log not found at %s", path)
        return []
    records: List[Dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8") as fh:
            for ln, line in enumerate(fh, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    logger.debug("skipping malformed log line %d", ln)
                    continue
                if isinstance(obj, dict):
                    records.append(obj)
    except OSError as exc:  # pragma: no cover - filesystem edge case
        logger.warning("could not read prediction log %s: %s", path, exc)
        return []
    return records


# ─────────────────────────────────────────────────────────────────────────────
# Numeric helpers (lazy numpy, pure-python fallback)
# ─────────────────────────────────────────────────────────────────────────────

def _floats(records: List[Dict[str, Any]], key: str) -> List[float]:
    """Extract a numeric column, dropping missing / non-numeric values."""
    out: List[float] = []
    for r in records:
        v = r.get(key)
        if v is None:
            continue
        try:
            f = float(v)
        except (TypeError, ValueError):
            continue
        if math.isnan(f) or math.isinf(f):
            continue
        out.append(f)
    return out


def _summary_stats(values: List[float]) -> Dict[str, Any]:
    """mean / p95 / min / max / std for a numeric column (numpy if available)."""
    if not values:
        return {"n": 0, "mean": None, "p95": None, "min": None, "max": None, "std": None}
    try:
        import numpy as np

        arr = np.asarray(values, dtype=float)
        return {
            "n": int(arr.size),
            "mean": round(float(arr.mean()), 4),
            "p95": round(float(np.percentile(arr, 95)), 4),
            "min": round(float(arr.min()), 4),
            "max": round(float(arr.max()), 4),
            "std": round(float(arr.std()), 4),
        }
    except Exception as exc:  # numpy missing or failed — degrade gracefully
        logger.debug("numpy unavailable for summary stats (%s); using fallback", exc)
        s = sorted(values)
        n = len(s)
        mean = sum(s) / n
        # Nearest-rank p95 (matches numpy closely enough for monitoring).
        idx = min(n - 1, max(0, int(math.ceil(0.95 * n)) - 1))
        var = sum((x - mean) ** 2 for x in s) / n
        return {
            "n": n,
            "mean": round(mean, 4),
            "p95": round(s[idx], 4),
            "min": round(s[0], 4),
            "max": round(s[-1], 4),
            "std": round(math.sqrt(var), 4),
        }


def _time_range(records: List[Dict[str, Any]]) -> Dict[str, Optional[str]]:
    """First/last ``ts`` timestamps present in the log (lexicographic on ISO-8601)."""
    stamps = [str(r["ts"]) for r in records if r.get("ts")]
    if not stamps:
        return {"start": None, "end": None}
    stamps.sort()
    return {"start": stamps[0], "end": stamps[-1]}


def _distribution(counts: Counter, keys: Optional[Tuple[str, ...]] = None) -> Dict[str, Any]:
    """Turn a Counter into a {counts, rates} block over a fixed or observed key set."""
    total = sum(counts.values())
    if keys is None:
        keys = tuple(sorted(counts.keys()))
    out_counts = {k: int(counts.get(k, 0)) for k in keys}
    out_rates = {
        k: (round(out_counts[k] / total, 4) if total else 0.0) for k in keys
    }
    return {"counts": out_counts, "rates": out_rates}


# ─────────────────────────────────────────────────────────────────────────────
# Public API: monitoring snapshot
# ─────────────────────────────────────────────────────────────────────────────

def monitoring_report(cfg: AppConfig, log_path: str = None) -> dict:
    """Aggregate the prediction log into a production health snapshot.

    Parameters
    ----------
    cfg:
        Active :class:`AppConfig` (used for the default log path + thresholds).
    log_path:
        Optional explicit path to a JSONL prediction log. Defaults to
        ``cfg.serving.prediction_log_path``.

    Returns
    -------
    dict
        On success::

            {
              "generated_at": ...,
              "log_path": ...,
              "total_predictions": int,
              "time_range": {"start", "end"},
              "action_distribution": {"counts": {...}, "rates": {...}},
              "review_rate": float,            # human-in-the-loop load
              "category_distribution": {"counts": {...}, "rates": {...}},
              "route_distribution": {"counts": {...}, "rates": {...}},
              "confidence": {n, mean, p95, ...},
              "match_score": {n, mean, p95, ...},
              "gaps": {mean, p95, ...},
              "report_path": ...,
            }

        For a missing/empty log: ``{"note": "no logs", ...}``.

    The result is also written to ``runs/monitoring/monitoring-<stamp>.json``.
    """
    path = _resolve_log_path(cfg, log_path)
    records = _read_records(path)

    if not records:
        result: Dict[str, Any] = {
            "note": "no logs",
            "generated_at": utc_now_iso(),
            "log_path": str(path),
            "total_predictions": 0,
        }
        _write_report(result, prefix="monitoring")
        return result

    total = len(records)

    # --- action distribution + REVIEW rate (human-in-the-loop signal) ---
    action_counts: Counter = Counter()
    unknown_actions = 0
    for r in records:
        a = _normalize_action(r.get("action"))
        if a is None:
            unknown_actions += 1
            continue
        action_counts[a] += 1
    action_dist = _distribution(action_counts, keys=_ACTIONS)
    review_rate = action_dist["rates"].get("review", 0.0)

    # --- category + route distributions ---
    category_counts = Counter(
        str(r.get("category")) for r in records if r.get("category") not in (None, "")
    )
    route_counts = Counter(
        str(r.get("route")) for r in records if r.get("route") not in (None, "")
    )

    # --- numeric summaries ---
    confidence_stats = _summary_stats(_floats(records, "overall_confidence"))
    match_stats = _summary_stats(_floats(records, "match_score"))
    gap_stats = _summary_stats(_floats(records, "n_gaps"))

    # --- low-confidence rate vs the configured threshold (early-warning) ---
    low_thr = float(getattr(cfg.agent, "low_confidence_threshold", 0.45))
    conf_vals = _floats(records, "overall_confidence")
    low_conf_n = sum(1 for v in conf_vals if v < low_thr)
    low_conf_rate = round(low_conf_n / len(conf_vals), 4) if conf_vals else 0.0

    result = {
        "generated_at": utc_now_iso(),
        "log_path": str(path),
        "total_predictions": total,
        "time_range": _time_range(records),
        "action_distribution": action_dist,
        "review_rate": review_rate,
        "unknown_actions": unknown_actions,
        "category_distribution": _distribution(category_counts),
        "route_distribution": _distribution(route_counts),
        "confidence": confidence_stats,
        "match_score": match_stats,
        "gaps": gap_stats,
        "low_confidence": {
            "threshold": low_thr,
            "count": low_conf_n,
            "rate": low_conf_rate,
        },
    }

    out_path = _write_report(result, prefix="monitoring")
    if out_path is not None:
        result["report_path"] = str(out_path)
    return result


# ─────────────────────────────────────────────────────────────────────────────
# Drift maths: PSI + KL / JS divergence
# ─────────────────────────────────────────────────────────────────────────────

def _aligned_distributions(
    ref_counts: Counter, cur_counts: Counter, eps: float = 1e-6
) -> Tuple[List[str], List[float], List[float]]:
    """Align two category Counters onto a shared vocabulary of normalised probs.

    Buckets are smoothed by ``eps`` and renormalised so neither distribution has
    a zero bin (PSI/KL are undefined on empty bins).
    """
    labels = sorted(set(ref_counts) | set(cur_counts))
    ref_total = sum(ref_counts.values()) or 1
    cur_total = sum(cur_counts.values()) or 1
    ref_p = [ref_counts.get(k, 0) / ref_total for k in labels]
    cur_p = [cur_counts.get(k, 0) / cur_total for k in labels]
    # Smooth + renormalise.
    ref_p = [p + eps for p in ref_p]
    cur_p = [p + eps for p in cur_p]
    rs, cs = sum(ref_p), sum(cur_p)
    ref_p = [p / rs for p in ref_p]
    cur_p = [p / cs for p in cur_p]
    return labels, ref_p, cur_p


def _psi(ref_p: List[float], cur_p: List[float]) -> Tuple[float, List[Dict[str, Any]]]:
    """Population Stability Index between two aligned probability vectors.

    PSI = Σ (cur - ref) * ln(cur / ref). Implemented with numpy when present,
    otherwise pure Python. Returns the total PSI and a per-bin contribution
    breakdown (useful for explaining *which* category drove the drift).
    """
    try:
        import numpy as np

        ref = np.asarray(ref_p, dtype=float)
        cur = np.asarray(cur_p, dtype=float)
        contrib = (cur - ref) * np.log(cur / ref)
        total = float(np.sum(contrib))
        per_bin = [float(c) for c in contrib]
    except Exception as exc:  # numpy missing — pure-python fallback
        logger.debug("numpy unavailable for PSI (%s); using fallback", exc)
        per_bin = [(c - r) * math.log(c / r) for r, c in zip(ref_p, cur_p)]
        total = sum(per_bin)
    breakdown = [{"contribution": round(c, 6)} for c in per_bin]
    return round(total, 6), breakdown


def _kl_divergence(p: List[float], q: List[float]) -> float:
    """KL(p || q) in nats for two aligned probability vectors."""
    try:
        import numpy as np

        pa = np.asarray(p, dtype=float)
        qa = np.asarray(q, dtype=float)
        return float(np.sum(pa * np.log(pa / qa)))
    except Exception:
        return sum(pi * math.log(pi / qi) for pi, qi in zip(p, q))


def _js_divergence(p: List[float], q: List[float]) -> float:
    """Jensen-Shannon divergence (symmetric, bounded) in nats."""
    m = [(pi + qi) / 2.0 for pi, qi in zip(p, q)]
    return 0.5 * _kl_divergence(p, m) + 0.5 * _kl_divergence(q, m)


def _psi_band(psi: float) -> str:
    """Industry-standard PSI interpretation bands."""
    if psi < 0.1:
        return "stable"
    if psi < 0.2:
        return "minor"
    return "significant"


# ─────────────────────────────────────────────────────────────────────────────
# Public API: drift report
# ─────────────────────────────────────────────────────────────────────────────

def drift_report(cfg: AppConfig, reference_path: str, current_path: str) -> dict:
    """Compare two prediction logs and quantify category-distribution drift.

    Parameters
    ----------
    cfg:
        Active :class:`AppConfig`.
    reference_path:
        JSONL log for the *reference* window (the "known good" baseline, e.g.
        launch week or the training-time distribution).
    current_path:
        JSONL log for the *current* window under monitoring.

    Returns
    -------
    dict
        PSI (with per-category contributions), KL(current||reference),
        Jensen-Shannon divergence, a ``drift`` boolean (PSI > 0.2) and the
        reference / current category distributions. Missing/empty logs return
        ``{"note": "no logs", ...}``.

    The result is written to ``runs/monitoring/monitoring-<stamp>.json``.
    """
    ref_records = _read_records(Path(reference_path))
    cur_records = _read_records(Path(current_path))

    if not ref_records or not cur_records:
        result: Dict[str, Any] = {
            "note": "no logs",
            "generated_at": utc_now_iso(),
            "reference_path": str(reference_path),
            "current_path": str(current_path),
            "reference_n": len(ref_records),
            "current_n": len(cur_records),
        }
        _write_report(result, prefix="monitoring")
        return result

    # Category distribution is our drift signal of choice (the model's output
    # mix is what downstream consumers depend on). The same machinery would
    # work for actions or routes by swapping the column below.
    ref_counts = Counter(
        str(r.get("category")) for r in ref_records if r.get("category") not in (None, "")
    )
    cur_counts = Counter(
        str(r.get("category")) for r in cur_records if r.get("category") not in (None, "")
    )

    if not ref_counts or not cur_counts:
        result = {
            "note": "no logs",
            "reason": "no category labels in one or both logs",
            "generated_at": utc_now_iso(),
            "reference_path": str(reference_path),
            "current_path": str(current_path),
            "reference_n": len(ref_records),
            "current_n": len(cur_records),
        }
        _write_report(result, prefix="monitoring")
        return result

    labels, ref_p, cur_p = _aligned_distributions(ref_counts, cur_counts)
    psi_total, per_bin = _psi(ref_p, cur_p)
    # Attach the human-readable label to each per-bin contribution.
    psi_by_category = [
        {"category": lab, "reference_p": round(rp, 4), "current_p": round(cp, 4),
         "contribution": bin_["contribution"]}
        for lab, rp, cp, bin_ in zip(labels, ref_p, cur_p, per_bin)
    ]
    # Sort by absolute contribution so the top drivers of drift surface first.
    psi_by_category.sort(key=lambda d: abs(d["contribution"]), reverse=True)

    kl = _kl_divergence(cur_p, ref_p)   # KL(current || reference)
    js = _js_divergence(ref_p, cur_p)

    drift = psi_total > 0.2

    result = {
        "generated_at": utc_now_iso(),
        "reference_path": str(reference_path),
        "current_path": str(current_path),
        "reference_n": len(ref_records),
        "current_n": len(cur_records),
        "metric": "category_distribution",
        "psi": psi_total,
        "psi_band": _psi_band(psi_total),
        "psi_by_category": psi_by_category,
        "kl_divergence_current_vs_reference": round(kl, 6),
        "js_divergence": round(js, 6),
        "drift": bool(drift),
        "drift_threshold": 0.2,
        "reference_distribution": _distribution(ref_counts),
        "current_distribution": _distribution(cur_counts),
    }

    out_path = _write_report(result, prefix="monitoring")
    if out_path is not None:
        result["report_path"] = str(out_path)
    return result


# ─────────────────────────────────────────────────────────────────────────────
# Artifact writing
# ─────────────────────────────────────────────────────────────────────────────

def _write_report(result: Dict[str, Any], prefix: str = "monitoring") -> Optional[Path]:
    """Persist ``result`` to ``runs/monitoring/<prefix>-<stamp>.json``.

    Writing must never crash the caller — on any IO error we log a warning and
    return ``None`` so the in-memory result is still returned to the autopilot.
    """
    try:
        out_dir = run_dir() / "monitoring"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{prefix}-{utc_stamp()}.json"
        out_path.write_text(
            json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        logger.info("wrote monitoring report to %s", out_path)
        return out_path
    except Exception as exc:  # pragma: no cover - filesystem edge case
        logger.warning("could not write monitoring report: %s", exc)
        return None

"""Latency / throughput benchmarking for the screening pipeline.

This module measures the *end-to-end* wall-clock cost of the agent so the
submission can report concrete service-level numbers (p50/p95/p99 latency and
throughput).  Two granularities are provided:

* :func:`benchmark` — times the full :meth:`ScreeningAgent.screen` call
  (parse → classify → route → skills → match → gap → decide), i.e. exactly what
  a single ``/screen`` API request pays.
* :func:`benchmark_classifier` — times only the classify tool, isolating the
  router/category model from the rest of the spine.

Design notes
------------
* The agent (and therefore every heavy model) is built **once** before timing,
  so we measure steady-state request latency, not one-off model load.
* A configurable number of *warmup* iterations run untimed first.  This pays the
  lazy-import / JIT / cache-fill costs (torch kernels, tokenizer warmup, the
  sentence-transformer's first forward pass) so they don't pollute the
  percentiles.
* :func:`numpy.percentile` is imported lazily and the whole routine degrades
  gracefully: if numpy is missing we fall back to a pure-Python percentile, and
  any unexpected error still returns a partial result dict rather than crashing
  the autopilot.
* We never write resume text to disk — only aggregate timing stats and model
  version strings.
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional

from ..config import AppConfig, run_dir
from ..logging_utils import JsonlLogger, get_logger, utc_stamp
from ..agent.screening_agent import ScreeningAgent
from ..data.samples import SAMPLE_JD, SAMPLE_RESUMES

logger = get_logger(__name__)

__all__ = ["benchmark", "benchmark_classifier"]


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _percentiles(samples_ms: List[float]) -> Dict[str, float]:
    """Return p50/p95/p99/mean/min/max in ms for a list of latencies.

    Uses :func:`numpy.percentile` when available (linear interpolation, matching
    the convention used elsewhere in the package) and falls back to a small
    pure-Python implementation when numpy is unavailable, so the benchmark never
    hard-fails on a minimal install.
    """
    if not samples_ms:
        return {"p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0,
                "mean_ms": 0.0, "min_ms": 0.0, "max_ms": 0.0}

    try:
        import numpy as np

        arr = np.asarray(samples_ms, dtype="float64")
        p50, p95, p99 = (float(x) for x in np.percentile(arr, [50, 95, 99]))
        return {
            "p50_ms": round(p50, 3),
            "p95_ms": round(p95, 3),
            "p99_ms": round(p99, 3),
            "mean_ms": round(float(arr.mean()), 3),
            "min_ms": round(float(arr.min()), 3),
            "max_ms": round(float(arr.max()), 3),
        }
    except Exception as exc:  # numpy missing or any numeric error → pure-Python
        logger.warning("numpy.percentile unavailable (%s); using pure-Python fallback.", exc)
        return _percentiles_py(samples_ms)


def _percentiles_py(samples_ms: List[float]) -> Dict[str, float]:
    """Pure-Python p50/p95/p99 (linear interpolation, numpy-compatible)."""
    ordered = sorted(samples_ms)
    n = len(ordered)

    def pct(q: float) -> float:
        if n == 1:
            return ordered[0]
        rank = (q / 100.0) * (n - 1)
        lo = int(rank)
        hi = min(lo + 1, n - 1)
        frac = rank - lo
        return ordered[lo] + (ordered[hi] - ordered[lo]) * frac

    return {
        "p50_ms": round(pct(50), 3),
        "p95_ms": round(pct(95), 3),
        "p99_ms": round(pct(99), 3),
        "mean_ms": round(sum(ordered) / n, 3),
        "min_ms": round(ordered[0], 3),
        "max_ms": round(ordered[-1], 3),
    }


def _resume_cycle(n: int) -> List[tuple]:
    """Cycle the built-in sample resumes to exactly ``n`` (name, text) pairs."""
    items = list(SAMPLE_RESUMES.items())
    if not items:  # defensive: should never happen, samples ship with the pkg
        return []
    return [items[i % len(items)] for i in range(max(0, n))]


def _model_versions(agent: ScreeningAgent) -> Dict[str, str]:
    """Best-effort snapshot of model versions exercised by a single screen run.

    We run one (untimed, already part of warmup) screen and read the populated
    ``model_versions`` off the resulting :class:`AgentState`.  Failure here is
    non-fatal — we just return an empty mapping.
    """
    try:
        name, text = next(iter(SAMPLE_RESUMES.items()))
        state = agent.screen(text=text, filename=name, jd_text=SAMPLE_JD,
                             resume_id="benchmark_version_probe")
        return dict(getattr(state, "model_versions", {}) or {})
    except Exception as exc:
        logger.warning("Could not capture model versions (%s).", exc)
        return {}


def _write_report(category: str, name: str, payload: Dict) -> Optional[str]:
    """Write ``payload`` as JSON under ``run_dir()/<category>/<name>-<stamp>.json``.

    Returns the path written (as ``str``) or ``None`` if the write failed; a
    failed write must never crash the benchmark, only forfeit the artifact.
    """
    try:
        out_dir = run_dir() / category
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{name}-{utc_stamp()}.json"
        # JsonlLogger.log writes one JSON record per line; for a single-record
        # report that yields a valid, greppable artifact.
        JsonlLogger(out_path).log("benchmark", **payload)
        logger.info("Wrote benchmark report -> %s", out_path)
        return str(out_path)
    except Exception as exc:
        logger.warning("Failed to write benchmark report (%s).", exc)
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def benchmark(cfg: AppConfig, n: int = 200, warmup: int = 10) -> dict:
    """Benchmark the full end-to-end :meth:`ScreeningAgent.screen` path.

    Builds a :class:`ScreeningAgent` once, runs ``warmup`` untimed screens to
    warm caches/kernels, then times ``n`` screens over the built-in sample
    resumes (cycled) against :data:`SAMPLE_JD`.

    Parameters
    ----------
    cfg:
        The application config (models, thresholds, serving paths).
    n:
        Number of *timed* iterations.  Defaults to 200.
    warmup:
        Number of *untimed* iterations run first.  Defaults to 10.

    Returns
    -------
    dict
        ``{n, warmup, p50_ms, p95_ms, p99_ms, mean_ms, throughput_per_s,
        model_versions, ...}``.  The same dict is also persisted under
        ``run_dir()/benchmarks/benchmark-<stamp>.json``.
    """
    n = max(0, int(n))
    warmup = max(0, int(warmup))

    result: Dict = {
        "kind": "screen",
        "n": n,
        "warmup": warmup,
        "p50_ms": 0.0,
        "p95_ms": 0.0,
        "p99_ms": 0.0,
        "mean_ms": 0.0,
        "throughput_per_s": 0.0,
        "model_versions": {},
    }

    try:
        agent = ScreeningAgent(cfg)
    except Exception as exc:  # cannot build the agent → return the empty shell
        logger.warning("benchmark: could not build ScreeningAgent (%s).", exc)
        result["error"] = str(exc)
        _write_report("benchmarks", "benchmark", result)
        return result

    # Capture model versions up front (this call also serves as a warmup run).
    result["model_versions"] = _model_versions(agent)

    cycle = _resume_cycle(max(n, warmup))
    if not cycle:
        logger.warning("benchmark: no sample resumes available.")
        _write_report("benchmarks", "benchmark", result)
        return result

    # ---- warmup (untimed) --------------------------------------------------
    for i in range(warmup):
        name, text = cycle[i % len(cycle)]
        try:
            agent.screen(text=text, filename=name, jd_text=SAMPLE_JD,
                         resume_id=f"warmup-{i}")
        except Exception as exc:
            logger.debug("warmup screen %d failed: %s", i, exc)

    # ---- timed loop --------------------------------------------------------
    samples_ms: List[float] = []
    wall_t0 = time.perf_counter()
    for i in range(n):
        name, text = cycle[i % len(cycle)]
        t0 = time.perf_counter()
        try:
            agent.screen(text=text, filename=name, jd_text=SAMPLE_JD,
                         resume_id=f"bench-{i}")
        except Exception as exc:
            # Count failures as the time spent up to the exception so a flaky
            # tool can't silently shrink the percentiles; log and continue.
            logger.debug("timed screen %d failed: %s", i, exc)
        samples_ms.append((time.perf_counter() - t0) * 1000.0)
    wall_elapsed = time.perf_counter() - wall_t0

    result.update(_percentiles(samples_ms))
    result["throughput_per_s"] = round(len(samples_ms) / wall_elapsed, 3) if wall_elapsed > 0 else 0.0
    result["wall_elapsed_s"] = round(wall_elapsed, 3)

    _write_report("benchmarks", "benchmark", result)
    return result


def benchmark_classifier(cfg: AppConfig, n: int = 200) -> dict:
    """Benchmark only the classify tool (the router/category model).

    Isolates :meth:`ClassifierTool.run` from the rest of the agent spine so the
    submission can attribute latency to the classification step specifically.
    Uses a small fixed warmup of ``min(10, n)`` untimed runs.

    Parameters
    ----------
    cfg:
        The application config.
    n:
        Number of *timed* iterations.  Defaults to 200.

    Returns
    -------
    dict
        ``{kind: 'classifier', n, warmup, p50_ms, p95_ms, p99_ms, mean_ms,
        throughput_per_s, model_versions, ...}``, also persisted under
        ``run_dir()/benchmarks/benchmark-classifier-<stamp>.json``.
    """
    n = max(0, int(n))
    warmup = min(10, n)

    result: Dict = {
        "kind": "classifier",
        "n": n,
        "warmup": warmup,
        "p50_ms": 0.0,
        "p95_ms": 0.0,
        "p99_ms": 0.0,
        "mean_ms": 0.0,
        "throughput_per_s": 0.0,
        "model_versions": {},
    }

    try:
        agent = ScreeningAgent(cfg)
        classify_tool = agent.classifier_tool
    except Exception as exc:
        logger.warning("benchmark_classifier: could not build ScreeningAgent (%s).", exc)
        result["error"] = str(exc)
        _write_report("benchmarks", "benchmark-classifier", result)
        return result

    # Record the classifier tool version (and its sibling tools for context).
    try:
        result["model_versions"] = {classify_tool.name: getattr(classify_tool, "version", "1.0.0")}
    except Exception:  # pragma: no cover - extremely defensive
        result["model_versions"] = {}

    cycle = _resume_cycle(max(n, warmup))
    if not cycle:
        logger.warning("benchmark_classifier: no sample resumes available.")
        _write_report("benchmarks", "benchmark-classifier", result)
        return result

    # ---- warmup (untimed) --------------------------------------------------
    for i in range(warmup):
        _name, text = cycle[i % len(cycle)]
        try:
            classify_tool.run(text=text)
        except Exception as exc:
            logger.debug("warmup classify %d failed: %s", i, exc)

    # ---- timed loop --------------------------------------------------------
    samples_ms: List[float] = []
    wall_t0 = time.perf_counter()
    for i in range(n):
        _name, text = cycle[i % len(cycle)]
        t0 = time.perf_counter()
        try:
            classify_tool.run(text=text)
        except Exception as exc:
            logger.debug("timed classify %d failed: %s", i, exc)
        samples_ms.append((time.perf_counter() - t0) * 1000.0)
    wall_elapsed = time.perf_counter() - wall_t0

    result.update(_percentiles(samples_ms))
    result["throughput_per_s"] = round(len(samples_ms) / wall_elapsed, 3) if wall_elapsed > 0 else 0.0
    result["wall_elapsed_s"] = round(wall_elapsed, 3)

    _write_report("benchmarks", "benchmark-classifier", result)
    return result

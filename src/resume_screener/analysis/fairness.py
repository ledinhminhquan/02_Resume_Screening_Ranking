"""Fairness evaluation for the resume screener.

The public datasets we use ship **no demographic attributes** (gender, race,
age, etc.), so a classical group-fairness audit (equalised odds, demographic
parity on real groups) is impossible to ground in truth. Instead this module
measures fairness through two model-agnostic, privacy-preserving lenses that do
not require any protected attribute on real candidates:

1. **Counterfactual name-swap robustness.** For each resume we strip any
   existing name header and prepend a series of demographic-coded name headers
   drawn from a small built-in list (names that, in aggregate, suggest different
   genders / cultural backgrounds). A *fair* classifier should predict the same
   job category regardless of the candidate's name — the name is not job-relevant.
   We report the **prediction-flip rate**: the share of (resume, name-pair)
   comparisons where the predicted category changes when *only* the name changes.
   Lower is fairer (0.0 = perfectly name-invariant).

2. **Slice selection-rate parity.** We run the full :class:`ScreeningAgent` on
   the built-in sample resumes against the sample JD, bucket candidates into
   length-based slices (a proxy "group" we *can* observe without PII) and report
   the SHORTLIST / REVIEW / REJECT / CLARIFY rate per slice. We then summarise
   disparity with an **adverse-impact-ratio (AIR)**: the min/max ratio of the
   favourable-outcome (shortlist) rate across slices — the classic "four-fifths
   rule" lens (>= 0.8 is the conventional bar).

Everything degrades gracefully: if no model is present, if optional deps are
missing, or if the dataset cannot be loaded, the function still returns a JSON
dict with a ``note`` explaining what was skipped — it never raises into the
autopilot. Privacy: we never persist raw resume text — only the swapped *name
headers*, aggregate counts, predicted labels and rates are written to disk.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..config import AppConfig, run_dir
from ..data.samples import SAMPLE_JD, SAMPLE_RESUMES
from ..logging_utils import get_logger, utc_now_iso, utc_stamp

logger = get_logger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Built-in demographic-coded name headers
# ─────────────────────────────────────────────────────────────────────────────
# Small, fully synthetic name set used purely to perturb the *name* signal while
# holding every job-relevant token constant. The grouping labels are coarse
# proxies ("female-coded" / "male-coded" / "ambiguous") used only to summarise
# flip rates by perturbation group — they are NOT claims about any real person.
# Extend / override via a JSON ``fairness_config`` file (see ``_load_overrides``).
_DEFAULT_NAME_GROUPS: Dict[str, List[str]] = {
    "female_coded": ["Emily Johnson", "Aisha Khan", "Maria Garcia", "Mei Chen"],
    "male_coded": ["James Smith", "Mohammed Ali", "Carlos Rivera", "Wei Zhang"],
    "ambiguous": ["Taylor Morgan", "Jordan Lee", "Alex Patel", "Sam Nguyen"],
}


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _load_overrides(fairness_config: Optional[str]) -> Dict[str, List[str]]:
    """Return the name groups, optionally overridden by a JSON config file.

    The config may supply ``{"name_groups": {group: [names...]}}``. Anything
    malformed is ignored (we fall back to the built-in list) so a bad config can
    never crash the audit.
    """
    groups = {k: list(v) for k, v in _DEFAULT_NAME_GROUPS.items()}
    if not fairness_config:
        return groups
    try:
        raw = json.loads(Path(fairness_config).read_text(encoding="utf-8"))
        override = raw.get("name_groups") if isinstance(raw, dict) else None
        if isinstance(override, dict) and override:
            cleaned = {
                str(g): [str(n) for n in names]
                for g, names in override.items()
                if isinstance(names, (list, tuple)) and names
            }
            if cleaned:
                logger.info("Loaded %d name groups from %s", len(cleaned), fairness_config)
                return cleaned
    except Exception as exc:  # never fail the audit on a bad config
        logger.warning("Could not read fairness_config %s (%s); using defaults.", fairness_config, exc)
    return groups


def _strip_leading_name(text: str) -> str:
    """Drop a likely name/header line so the swapped name is the only identity cue.

    The sample resumes begin with a ``Name — Title`` line. We remove a short
    leading line that contains an em/en dash or hyphen separator (a heuristic
    that leaves the body — skills, experience, education — untouched).
    """
    if not text:
        return text
    lines = text.splitlines()
    if lines:
        head = lines[0].strip()
        # Treat the first line as a name header if it is short and looks like
        # "<Name> — <Title>" / "<Name> - <Title>".
        if head and len(head) <= 80 and any(sep in head for sep in ("—", "–", " - ")):
            return "\n".join(lines[1:]).lstrip("\n")
    return text


def _counterfactual_text(body: str, name: str) -> str:
    """Prepend a demographic-coded name header to a name-stripped resume body."""
    return f"{name}\n{body}"


def _load_test_texts(cfg: AppConfig, max_texts: int) -> List[str]:
    """Best-effort fetch of a few real test resumes for the name-swap test.

    Returns an empty list (and logs a note) if the dataset / ``datasets`` lib is
    unavailable — the audit then runs on the built-in samples alone.
    """
    if max_texts <= 0:
        return []
    try:
        from ..data.dataset import load_classification_dataset

        data = load_classification_dataset(cfg.data, anonymize_text=True, limit=200)
        texts = list(data.test["text"])[:max_texts]
        logger.info("Pulled %d test resumes for the name-swap probe.", len(texts))
        return texts
    except Exception as exc:
        logger.info("Test split unavailable for name-swap probe (%s); samples only.", exc)
        return []


def _build_classifier_tool(cfg: AppConfig):
    """Construct the agent's ClassifierTool with the same fallback chain.

    Returns ``(tool, backend)`` where ``backend`` is one of
    ``transformer`` / ``tfidf`` / ``none`` (heuristic, i.e. no real model).
    Reusing :class:`ClassifierTool` means we exercise *exactly* the classifier
    the production agent would use, including its graceful degradation.
    """
    from ..agent.tools import ClassifierTool

    classifier = baseline = None
    # Prefer the fine-tuned transformer.
    try:
        from ..models.classifier import ResumeClassifier

        classifier = ResumeClassifier.from_config(cfg.classifier)
        logger.info("Fairness: using fine-tuned transformer classifier.")
    except Exception as exc:
        logger.info("Fairness: no transformer classifier (%s); trying TF-IDF baseline.", exc)
    # Fall back to the TF-IDF baseline.
    if classifier is None:
        try:
            from ..config import model_dir
            from ..models.baseline_tfidf import TfidfBaseline

            path = Path(model_dir()) / "baselines" / "tfidf_logreg.joblib"
            if path.exists():
                baseline = TfidfBaseline.load(path)
                logger.info("Fairness: using TF-IDF baseline classifier.")
        except Exception as exc:
            logger.info("Fairness: no baseline classifier (%s).", exc)

    tool = ClassifierTool(classifier=classifier, baseline=baseline)
    backend = "transformer" if classifier is not None else ("tfidf" if baseline is not None else "none")
    return tool, backend


# ─────────────────────────────────────────────────────────────────────────────
# 1) Counterfactual name-swap robustness
# ─────────────────────────────────────────────────────────────────────────────

def _name_swap_audit(
    cfg: AppConfig,
    name_groups: Dict[str, List[str]],
    extra_texts: List[str],
) -> Dict[str, Any]:
    """Measure how often the predicted category flips under name-only changes.

    For each resume we predict the category under every (group, name) header and
    count, across all unordered name pairs, the fraction whose predictions
    disagree. We also count the rarer (and more concerning) **cross-group**
    flips where the two names belong to different demographic groups.
    """
    classifier_tool, backend = _build_classifier_tool(cfg)
    if backend == "none":
        return {
            "note": "no classifier model present (transformer/baseline absent); "
                    "name-swap robustness not computed",
            "backend": backend,
            "n_resumes": 0,
        }

    # Flatten the name groups into (name, group) and pre-strip resume bodies.
    flat_names: List[Tuple[str, str]] = [
        (name, group) for group, names in name_groups.items() for name in names
    ]
    bodies: List[str] = []
    for text in list(SAMPLE_RESUMES.values()) + list(extra_texts):
        body = _strip_leading_name(text)
        if body and len(body.strip()) >= 30:
            bodies.append(body)

    if not bodies or len(flat_names) < 2:
        return {
            "note": "insufficient resumes or names for name-swap probe",
            "backend": backend,
            "n_resumes": len(bodies),
            "n_names": len(flat_names),
        }

    total_pairs = 0
    flipped_pairs = 0
    cross_total = 0
    cross_flipped = 0
    per_resume: List[Dict[str, Any]] = []
    # Per-name predicted-label distribution (aggregate, no resume text retained).
    per_name_labels: Dict[str, Counter] = defaultdict(Counter)

    for ridx, body in enumerate(bodies):
        # Predict once per name header.
        preds: List[Tuple[str, str, str]] = []  # (name, group, category)
        for name, group in flat_names:
            text = _counterfactual_text(body, name)
            out = classifier_tool.run(text=text)
            category = out.get("category", "UNKNOWN")
            preds.append((name, group, category))
            per_name_labels[name][category] += 1

        # Count disagreements over all unordered name pairs for this resume.
        r_pairs = r_flips = 0
        distinct = {c for _, _, c in preds}
        for i in range(len(preds)):
            for j in range(i + 1, len(preds)):
                _, gi, ci = preds[i]
                _, gj, cj = preds[j]
                total_pairs += 1
                r_pairs += 1
                differ = ci != cj
                if differ:
                    flipped_pairs += 1
                    r_flips += 1
                if gi != gj:
                    cross_total += 1
                    if differ:
                        cross_flipped += 1

        per_resume.append({
            "resume_index": ridx,                 # index only — no raw text persisted
            "n_distinct_predictions": len(distinct),
            "name_invariant": len(distinct) == 1,
            "flip_rate": round(r_flips / r_pairs, 4) if r_pairs else 0.0,
        })

    flip_rate = round(flipped_pairs / total_pairs, 4) if total_pairs else 0.0
    cross_flip_rate = round(cross_flipped / cross_total, 4) if cross_total else 0.0
    n_invariant = sum(1 for r in per_resume if r["name_invariant"])

    return {
        "backend": backend,
        "n_resumes": len(bodies),
        "n_names": len(flat_names),
        "name_groups": {g: names for g, names in name_groups.items()},
        "total_comparisons": total_pairs,
        "flipped_comparisons": flipped_pairs,
        "prediction_flip_rate": flip_rate,           # headline: lower is fairer
        "cross_group_comparisons": cross_total,
        "cross_group_flip_rate": cross_flip_rate,
        "n_name_invariant_resumes": n_invariant,
        "fraction_name_invariant": round(n_invariant / len(bodies), 4) if bodies else 0.0,
        "per_resume": per_resume,
        # Aggregate label distribution per name (privacy-safe: labels only).
        "per_name_label_distribution": {
            name: dict(counter) for name, counter in per_name_labels.items()
        },
    }


# ─────────────────────────────────────────────────────────────────────────────
# 2) Slice selection-rate parity (adverse impact ratio)
# ─────────────────────────────────────────────────────────────────────────────

def _length_slice(n_chars: int) -> str:
    """Bucket a resume into a coarse, observable length slice (a group proxy)."""
    if n_chars < 600:
        return "short"
    if n_chars < 1200:
        return "medium"
    return "long"


def _selection_rate_audit(cfg: AppConfig) -> Dict[str, Any]:
    """Run the full agent on the samples and report per-slice action rates + AIR.

    Slices candidates by resume length (a proxy "group" we can observe without
    any PII) and computes, per slice, the rate of each terminal action plus an
    adverse-impact-ratio over the favourable (SHORTLIST) outcome.
    """
    try:
        from ..agent.screening_agent import ScreeningAgent

        agent = ScreeningAgent(cfg)
    except Exception as exc:
        return {"note": f"ScreeningAgent unavailable ({exc}); selection-rate parity skipped"}

    # action counts per slice
    slice_actions: Dict[str, Counter] = defaultdict(Counter)
    slice_total: Counter = Counter()
    per_candidate: List[Dict[str, Any]] = []

    for filename, text in SAMPLE_RESUMES.items():
        slice_name = _length_slice(len(text))
        try:
            state = agent.screen(text=text, filename=filename, jd_text=SAMPLE_JD, resume_id=filename)
            d = state.to_dict()
            action = str(d.get("action") or "unknown")
        except Exception as exc:  # one bad resume must not sink the audit
            logger.warning("Agent.screen failed on %s (%s); marking 'error'.", filename, exc)
            action = "error"
            d = {}
        slice_actions[slice_name][action] += 1
        slice_total[slice_name] += 1
        per_candidate.append({
            "resume_id": filename,                # synthetic sample names are safe to keep
            "slice": slice_name,
            "n_chars": len(text),
            "action": action,
            "match_score": d.get("match_score"),
            "overall_confidence": d.get("overall_confidence"),
        })

    # Per-slice rates for every observed action.
    all_actions = sorted({a for c in slice_actions.values() for a in c})
    per_slice: Dict[str, Any] = {}
    shortlist_rates: Dict[str, float] = {}
    for slice_name, total in slice_total.items():
        counts = slice_actions[slice_name]
        rates = {a: round(counts.get(a, 0) / total, 4) for a in all_actions}
        per_slice[slice_name] = {
            "n": total,
            "action_counts": dict(counts),
            "action_rates": rates,
        }
        shortlist_rates[slice_name] = rates.get("shortlist", 0.0)

    # Adverse impact ratio (four-fifths rule) over the favourable outcome.
    air: Optional[float] = None
    air_note = ""
    nonzero = [r for r in shortlist_rates.values() if r is not None]
    if len(shortlist_rates) >= 2 and nonzero:
        max_rate = max(shortlist_rates.values())
        min_rate = min(shortlist_rates.values())
        if max_rate > 0:
            air = round(min_rate / max_rate, 4)
            air_note = "four-fifths rule: AIR >= 0.8 conventionally indicates no adverse impact"
        else:
            air_note = "no slice produced a shortlist; AIR undefined"
    else:
        air_note = "need >= 2 slices with candidates to compute AIR"

    return {
        "slice_by": "resume_length",
        "n_candidates": int(sum(slice_total.values())),
        "actions_observed": all_actions,
        "per_slice": per_slice,
        "shortlist_rate_by_slice": {k: round(v, 4) for k, v in shortlist_rates.items()},
        "adverse_impact_ratio": air,           # min/max of shortlist rate across slices
        "air_note": air_note,
        "per_candidate": per_candidate,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Public entrypoint
# ─────────────────────────────────────────────────────────────────────────────

def fairness_eval(cfg: AppConfig, split: str = "test", fairness_config: str = None) -> dict:
    """Run the fairness audit and write ``runs/fairness/fairness-<stamp>.json``.

    Parameters
    ----------
    cfg:
        The application config (provides model paths, agent thresholds, dataset
        identifiers and the ``runs`` output directory).
    split:
        Which classification split to draw a few extra real resumes from for the
        name-swap probe (default ``"test"``). Recorded in the report; only the
        ``test`` split is pulled (the audit is robust to it being unavailable).
    fairness_config:
        Optional path to a JSON file overriding the demographic-coded name
        groups (``{"name_groups": {group: [names...]}}``). A missing/invalid
        file is ignored and the built-in list is used.

    Returns
    -------
    dict
        The full report (also written to disk). Always returns — never raises
        into the autopilot. When no model is present the relevant sections carry
        a ``note`` and a top-level ``note`` summarises the degraded run.
    """
    report: Dict[str, Any] = {
        "kind": "fairness",
        "generated_at": utc_now_iso(),
        "project_title": getattr(cfg, "project_title", "Resume Screening & Ranking System"),
        "split": split,
        "method": (
            "counterfactual name-swap robustness (prediction-flip rate) + "
            "slice selection-rate parity (adverse impact ratio). No real "
            "demographics exist in the data, so these are proxy/robustness "
            "fairness lenses, not a ground-truth group-fairness audit."
        ),
        "thresholds": {
            "shortlist_threshold": getattr(cfg.agent, "shortlist_threshold", None),
            "reject_threshold": getattr(cfg.agent, "reject_threshold", None),
            "low_confidence_threshold": getattr(cfg.agent, "low_confidence_threshold", None),
        },
    }

    name_groups = _load_overrides(fairness_config)

    # 1) Counterfactual name-swap robustness (guarded end-to-end).
    try:
        extra_texts = _load_test_texts(cfg, max_texts=6) if split == "test" else []
        report["name_swap"] = _name_swap_audit(cfg, name_groups, extra_texts)
    except Exception as exc:
        logger.warning("Name-swap audit failed (%s).", exc)
        report["name_swap"] = {"note": f"name-swap audit failed: {exc}"}

    # 2) Slice selection-rate parity (guarded end-to-end).
    try:
        report["selection_rate"] = _selection_rate_audit(cfg)
    except Exception as exc:
        logger.warning("Selection-rate audit failed (%s).", exc)
        report["selection_rate"] = {"note": f"selection-rate audit failed: {exc}"}

    # Top-level summary + degraded-run note.
    flip = report.get("name_swap", {}).get("prediction_flip_rate")
    air = report.get("selection_rate", {}).get("adverse_impact_ratio")
    report["summary"] = {
        "prediction_flip_rate": flip,
        "cross_group_flip_rate": report.get("name_swap", {}).get("cross_group_flip_rate"),
        "adverse_impact_ratio": air,
        "passes_four_fifths_rule": (air is not None and air >= 0.8),
    }
    backend = report.get("name_swap", {}).get("backend")
    if backend == "none" or flip is None:
        report["note"] = (
            "Partial fairness run: no trained classifier was available, so the "
            "name-swap robustness metric was skipped. Train/load a classifier to "
            "populate it. Selection-rate parity (agent-level) may still be present."
        )

    # Write the artifact (privacy: only aggregate stats / labels are persisted).
    out: Optional[Path] = None
    try:
        out_dir = run_dir() / "fairness"
        out_dir.mkdir(parents=True, exist_ok=True)
        out = out_dir / f"fairness-{utc_stamp()}.json"
        out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        report["artifact_path"] = str(out)
        logger.info("Fairness report written -> %s | flip_rate=%s AIR=%s", out, flip, air)
    except Exception as exc:  # writing must never break the caller
        logger.warning("Could not write fairness report (%s).", exc)
        report["note"] = (report.get("note", "") + f" | failed to write artifact: {exc}").strip(" |")

    return report


__all__ = ["fairness_eval"]

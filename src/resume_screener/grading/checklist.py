"""Rubric completeness self-check (PASS / WARN / FAIL per assignment requirement).

This module performs a *purely filesystem-level* audit of the repository so a
grader (or the autopilot) can answer one question at a glance: **"Is every
deliverable the rubric asks for actually present?"**

It deliberately has **no heavy dependencies** — it only walks the repo tree and
checks for the existence of files/directories. That keeps it robust: the
checklist must work even when optional ML dependencies (torch, transformers,
reportlab, …) are not installed, because it is often the very last gate run in a
fresh CI/Colab environment.

Output contract
---------------
``build_checklist(repo_root)`` returns::

    {
        "items": [ {"name": str, "status": "PASS|WARN|FAIL", "detail": str}, ... ],
        "summary": {"PASS": int, "WARN": int, "FAIL": int},
        # (plus a couple of convenience keys: generated_at, repo_root, ok)
    }

Status semantics
----------------
* ``PASS`` — the (required or optional) item exists.
* ``FAIL`` — a **required** item is missing. Any FAIL means the submission is
  incomplete and should block the final "ready to submit" gate.
* ``WARN`` — an **optional / nice-to-have** item is missing. It does not block
  submission but is surfaced so the author can decide.

Privacy note: this module only records *paths and existence flags* — it never
reads or copies resume content, so there is no PII risk in its outputs.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Only lightweight, always-available helpers from the package are imported at the
# top level. Everything here must keep working with zero optional deps installed.
from ..logging_utils import get_logger, utc_now_iso

__all__ = ["build_checklist", "write_checklist"]

logger = get_logger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Rubric specification
# ─────────────────────────────────────────────────────────────────────────────
#
# Each spec entry is ``(display_name, relative_path, kind, required)`` where:
#   * ``kind`` is "file" or "dir"
#   * ``required`` is True  -> missing => FAIL
#                    False -> missing => WARN (optional / bonus)
#
# Paths are POSIX-style relative to the repo root; we resolve them with pathlib
# so they work identically on Windows and POSIX.

_PACKAGE = "src/resume_screener"

# Key package modules that must exist for the system to be functional.
_KEY_MODULES: List[Tuple[str, str]] = [
    ("config module", f"{_PACKAGE}/config.py"),
    ("CLI entrypoint", f"{_PACKAGE}/cli.py"),
    ("screening agent", f"{_PACKAGE}/agent/screening_agent.py"),
    ("classifier model", f"{_PACKAGE}/models/classifier.py"),
    ("ranker model", f"{_PACKAGE}/models/ranker.py"),
    ("API service", f"{_PACKAGE}/api/main.py"),
]

# Top-level project directories the rubric requires.
_REQUIRED_DIRS: List[Tuple[str, str]] = [
    ("source dir", "src"),
    ("data dir", "data"),
    ("models dir", "models"),
    ("configs dir", "configs"),
    ("tests dir", "tests"),
    ("docs dir", "docs"),
]

# Top-level project files the rubric requires.
_REQUIRED_FILES: List[Tuple[str, str]] = [
    ("README", "README.md"),
    ("requirements", "requirements.txt"),
    ("pyproject", "pyproject.toml"),
    ("Dockerfile", "Dockerfile"),
]

# Required design / write-up documents under ``docs/``. The basename (without
# extension) must exist as ``docs/<name>.md``.
_REQUIRED_DOCS: List[str] = [
    "problem_definition",
    "data_description",
    "model_selection",
    "deployment",
    "agent_architecture",
    "continual_learning_monitoring",
    "privacy_robustness",
    "project_plan",
    "ethics_statement",
]


# ─────────────────────────────────────────────────────────────────────────────
# Low-level helpers
# ─────────────────────────────────────────────────────────────────────────────

def _make_item(name: str, status: str, detail: str) -> Dict[str, str]:
    """Construct a single checklist item dict in the canonical shape."""
    return {"name": name, "status": status, "detail": detail}


def _check_path(
    repo_root: Path,
    name: str,
    rel_path: str,
    *,
    kind: str = "file",
    required: bool = True,
) -> Dict[str, str]:
    """Return a checklist item for the existence of ``rel_path`` under ``repo_root``.

    ``kind`` is "file" or "dir". A missing required item is FAIL; a missing
    optional item is WARN. Any unexpected error is treated conservatively as a
    FAIL/WARN (so the audit never crashes the autopilot).
    """
    target = repo_root / rel_path
    try:
        if kind == "dir":
            exists = target.is_dir()
        else:
            exists = target.is_file()
    except OSError as exc:  # pragma: no cover - defensive: weird FS / perms
        # Treat an inaccessible path as "missing" but record why.
        logger.warning("checklist: could not stat %s (%s)", target, exc)
        exists = False

    if exists:
        return _make_item(name, "PASS", f"{rel_path} present")

    status = "FAIL" if required else "WARN"
    qualifier = "required" if required else "optional"
    return _make_item(name, status, f"{rel_path} missing ({qualifier})")


def _dir_has_files(
    directory: Path, *, patterns: Tuple[str, ...], recursive: bool = True
) -> bool:
    """Return True if ``directory`` contains at least one file matching any glob.

    Used to assert that directories such as ``notebooks/`` and ``tests/`` are not
    merely present-but-empty placeholders.
    """
    try:
        if not directory.is_dir():
            return False
        for pattern in patterns:
            globber = directory.rglob(pattern) if recursive else directory.glob(pattern)
            for candidate in globber:
                if candidate.is_file():
                    return True
    except OSError as exc:  # pragma: no cover - defensive
        logger.warning("checklist: could not scan %s (%s)", directory, exc)
    return False


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def build_checklist(repo_root: Path) -> Dict[str, object]:
    """Audit ``repo_root`` against the project rubric and return a report dict.

    Parameters
    ----------
    repo_root:
        Path to the repository root (the directory that contains ``src/``,
        ``docs/``, ``README.md`` …). Accepts a ``str`` for convenience.

    Returns
    -------
    dict
        ``{"items": [...], "summary": {"PASS": n, "WARN": n, "FAIL": n}, ...}``.
        Each item is ``{"name", "status", "detail"}`` with status in
        ``{"PASS", "WARN", "FAIL"}``. The report also carries ``generated_at``,
        ``repo_root`` and a boolean ``ok`` (True iff no FAIL items).
    """
    # Normalise input: be forgiving about ``str`` vs ``Path`` and relative paths.
    root = Path(repo_root).expanduser()
    try:
        root = root.resolve()
    except OSError:  # pragma: no cover - resolve can fail on broken symlinks
        pass

    items: List[Dict[str, str]] = []

    # 1) The package itself must exist (most fundamental check).
    items.append(
        _check_path(root, "resume_screener package", _PACKAGE, kind="dir", required=True)
    )
    # The package marker confirms it is an importable package, not a stray dir.
    items.append(
        _check_path(
            root,
            "package __init__",
            f"{_PACKAGE}/__init__.py",
            kind="file",
            required=True,
        )
    )

    # 2) Key modules inside the package.
    for name, rel in _KEY_MODULES:
        items.append(_check_path(root, name, rel, kind="file", required=True))

    # 3) Required top-level directories.
    for name, rel in _REQUIRED_DIRS:
        items.append(_check_path(root, name, rel, kind="dir", required=True))

    # 4) Required top-level files.
    for name, rel in _REQUIRED_FILES:
        items.append(_check_path(root, name, rel, kind="file", required=True))

    # 5) Required design documents under docs/.
    for doc in _REQUIRED_DOCS:
        rel = f"docs/{doc}.md"
        items.append(
            _check_path(root, f"docs/{doc}.md", rel, kind="file", required=True)
        )

    # 6) At least one notebook under notebooks/.
    #    The directory existing but empty is still a WARN (not a hard FAIL) since
    #    notebooks are a "nice to have" exploratory deliverable.
    notebooks_dir = root / "notebooks"
    if _dir_has_files(notebooks_dir, patterns=("*.ipynb",)):
        items.append(
            _make_item(
                "notebooks",
                "PASS",
                "at least one notebook under notebooks/",
            )
        )
    elif notebooks_dir.is_dir():
        items.append(
            _make_item(
                "notebooks",
                "WARN",
                "notebooks/ exists but contains no .ipynb files (optional)",
            )
        )
    else:
        items.append(
            _make_item(
                "notebooks",
                "WARN",
                "notebooks/ directory missing (optional)",
            )
        )

    # 7) At least one test under tests/ (test_*.py / *_test.py). Tests are a
    #    required deliverable, so an empty/missing tests dir is a FAIL.
    tests_dir = root / "tests"
    if _dir_has_files(tests_dir, patterns=("test_*.py", "*_test.py")):
        items.append(
            _make_item("tests", "PASS", "at least one test module under tests/")
        )
    elif tests_dir.is_dir():
        items.append(
            _make_item(
                "tests",
                "FAIL",
                "tests/ exists but contains no test modules (required)",
            )
        )
    else:
        # The required-dir check above already flagged a missing tests/ dir;
        # this second item makes the *content* gap explicit and is still a FAIL.
        items.append(
            _make_item("tests", "FAIL", "tests/ directory missing (required)")
        )

    # Tally the summary counts.
    summary = {"PASS": 0, "WARN": 0, "FAIL": 0}
    for item in items:
        status = item.get("status", "FAIL")
        summary[status] = summary.get(status, 0) + 1

    ok = summary["FAIL"] == 0
    logger.info(
        "checklist: %d PASS / %d WARN / %d FAIL (ok=%s) for %s",
        summary["PASS"],
        summary["WARN"],
        summary["FAIL"],
        ok,
        root,
    )

    return {
        "generated_at": utc_now_iso(),
        "repo_root": str(root),
        "items": items,
        "summary": summary,
        "ok": ok,
    }


def write_checklist(repo_root: Path, out_path: Optional[Path] = None) -> Path:
    """Build the checklist for ``repo_root`` and write it as JSON to ``out_path``.

    Parameters
    ----------
    repo_root:
        Repository root to audit (see :func:`build_checklist`).
    out_path:
        Destination JSON path. If omitted, the report is written under the
        configured run directory at
        ``run_dir()/grading-<utc_stamp>/checklist.json`` (parents created).

    Returns
    -------
    pathlib.Path
        The path that was actually written.
    """
    report = build_checklist(repo_root)

    # Resolve a default output location lazily so importing this module never
    # requires the config subsystem to be importable.
    if out_path is None:
        try:
            from ..config import run_dir
            from ..logging_utils import utc_stamp

            out_path = run_dir() / f"grading-{utc_stamp()}" / "checklist.json"
        except Exception as exc:  # pragma: no cover - degrade gracefully
            # Fall back to a deterministic path next to the repo if config/IO
            # helpers are unavailable for any reason.
            logger.warning(
                "checklist: could not resolve default run_dir (%s); "
                "falling back to repo-local path",
                exc,
            )
            out_path = Path(repo_root).expanduser() / "checklist.json"

    out_path = Path(out_path)
    try:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        logger.info("checklist: wrote report to %s", out_path)
    except OSError as exc:  # pragma: no cover - defensive: never crash autopilot
        logger.error("checklist: failed to write %s (%s)", out_path, exc)

    return out_path

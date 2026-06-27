"""Command-line interface — the single entrypoint for the whole system.

    resume-screener <command> [options]

Commands
--------
data            download + prepare datasets
train-baseline  fit the TF-IDF + LogisticRegression baseline
train           fine-tune the transformer classifier
train-ranker    fine-tune the bi-encoder (and optionally cross-encoder)
tune            hyperparameter tuning (baseline / transformer)
evaluate        baseline vs transformer comparison (+ error analysis artifacts)
error-analysis  privacy-preserving error analysis
fairness        fairness slice evaluation
benchmark       latency benchmark (p50/p95/p99)
screen          run the agent on one resume file (+ optional --jd)
match           rank a folder of resumes against a --jd file
demo-agent      run the agent on built-in sample resumes
serve           start the FastAPI server
monitor         build a monitoring report from prediction logs
generate-report generate the PDF report
generate-slides generate the PPTX slide deck
autopilot       one button: train -> eval -> analysis -> report + slides
grade           rubric completeness self-check
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

from .config import AppConfig, ensure_dirs, load_config
from .logging_utils import get_logger

logger = get_logger(__name__)


def _load(args) -> AppConfig:
    cfg = load_config(args.config) if getattr(args, "config", None) else AppConfig()
    ensure_dirs()
    return cfg


# ─────────────────────────────────────────────────────────────────────────────
# Command handlers
# ─────────────────────────────────────────────────────────────────────────────

def cmd_data(args):
    from .data.download_dataset import download_all, download_task
    if args.task == "all":
        download_all(anonymize=not args.no_anonymize)
    else:
        download_task(args.task, anonymize=not args.no_anonymize)


def cmd_train_baseline(args):
    from .training.train_classifier import train_baseline
    print(json.dumps(train_baseline(_load(args)), indent=2))


def cmd_train(args):
    from .training.train_classifier import train_classifier
    res = train_classifier(_load(args), limit=args.limit)
    print(json.dumps({"val_macro_f1": res["val"].get("eval_macro_f1"),
                      "test_macro_f1": res["test"].get("test_macro_f1"),
                      "model_dir": res["model_dir"]}, indent=2))


def cmd_train_ranker(args):
    from .training.train_ranker import train_bi_encoder, train_cross_encoder
    cfg = _load(args)
    out = {"bi_encoder": train_bi_encoder(cfg, limit=args.limit)}
    if args.cross:
        out["cross_encoder"] = train_cross_encoder(cfg)
    print(json.dumps(out, indent=2))


def cmd_tune(args):
    from .training.tune import tune_baseline, tune_transformer
    cfg = _load(args)
    out = tune_transformer(cfg, n_trials=args.n_trials) if args.target == "transformer" else tune_baseline(cfg, n_iter=args.n_iter)
    print(json.dumps(out, indent=2))


def cmd_evaluate(args):
    from .training.evaluate import evaluate
    res = evaluate(_load(args), split=args.split)
    print(json.dumps(res.get("summary", {}), indent=2))


def cmd_error_analysis(args):
    from .analysis.error_analysis import error_analysis
    print(json.dumps(error_analysis(_load(args), split=args.split), indent=2))


def cmd_fairness(args):
    from .analysis.fairness import fairness_eval
    print(json.dumps(fairness_eval(_load(args), split=args.split), indent=2))


def cmd_benchmark(args):
    from .analysis.latency import benchmark
    print(json.dumps(benchmark(_load(args), n=args.n, warmup=args.warmup), indent=2))


def cmd_screen(args):
    from .agent.screening_agent import ScreeningAgent
    cfg = _load(args)
    agent = ScreeningAgent(cfg)
    jd = Path(args.jd).read_text(encoding="utf-8") if args.jd else None
    state = agent.screen(raw_bytes=Path(args.resume).read_bytes(),
                         filename=Path(args.resume).name, jd_text=jd, bias_blind=args.bias_blind)
    print(json.dumps(state.to_dict(), indent=2, ensure_ascii=False))


def cmd_match(args):
    from .agent.screening_agent import ScreeningAgent
    from .data.parsing import parse_file
    cfg = _load(args)
    agent = ScreeningAgent(cfg)
    jd = Path(args.jd).read_text(encoding="utf-8")
    folder = Path(args.resumes)
    resumes = []
    for p in sorted(folder.glob("*")):
        if p.suffix.lower() in (".pdf", ".docx", ".txt"):
            resumes.append({"id": p.name, "text": parse_file(p).text})
    result = agent.rank(jd, resumes, top_k=args.top_k)
    print(json.dumps(result, indent=2, ensure_ascii=False))


def cmd_demo_agent(args):
    from .agent.screening_agent import ScreeningAgent
    from .data.samples import SAMPLE_RESUMES, SAMPLE_JD
    agent = ScreeningAgent(_load(args))
    for name, text in SAMPLE_RESUMES.items():
        state = agent.screen(text=text, filename=name, jd_text=SAMPLE_JD, resume_id=name)
        print(f"\n=== {name} ===")
        print(f"  action      : {state.action}")
        print(f"  category    : {state.category} ({state.category_conf:.2f})  route={state.route}")
        print(f"  match_score : {state.match_score:.2f}  conf={state.overall_confidence:.2f}")
        print(f"  rationale   : {state.rationale}")
        if state.clarifying_questions:
            print(f"  questions   : {state.clarifying_questions}")


def cmd_serve(args):
    import uvicorn
    import os
    if args.config:
        os.environ["RESUME_INFER_CONFIG"] = str(args.config)
    uvicorn.run("resume_screener.api.main:app", host=args.host, port=args.port, reload=False)


def cmd_monitor(args):
    from .monitoring.drift_report import monitoring_report
    print(json.dumps(monitoring_report(_load(args), log_path=args.log), indent=2))


def cmd_generate_report(args):
    from .autoreport.report_pdf import generate_report
    out = generate_report(_load(args), title=args.title, author=args.author)
    print(f"Report -> {out}")


def cmd_generate_slides(args):
    from .autoreport.slides_pptx import generate_slides
    out = generate_slides(_load(args), title=args.title, author=args.author)
    print(f"Slides -> {out}")


def cmd_autopilot(args):
    from .automation.autopilot import run_autopilot
    res = run_autopilot(_load(args), title=args.title, author=args.author,
                        run_tuning=args.tune, train=not args.no_train, limit=args.limit)
    print(json.dumps(res, indent=2))


def cmd_grade(args):
    from .grading.checklist import build_checklist
    repo = Path(args.repo) if args.repo else Path(__file__).resolve().parents[2]
    res = build_checklist(repo)
    print(json.dumps(res, indent=2))


# ─────────────────────────────────────────────────────────────────────────────
# Parser
# ─────────────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="resume-screener", description="Resume Screening & Ranking System")
    p.add_argument("--config", help="Path to a YAML config (configs/*.yaml)")
    sub = p.add_subparsers(dest="command", required=True)

    sp = sub.add_parser("data", help="download + prepare datasets")
    sp.add_argument("--task", choices=["all", "classification", "matching", "skills"], default="all")
    sp.add_argument("--no-anonymize", action="store_true")
    sp.set_defaults(func=cmd_data)

    sp = sub.add_parser("train-baseline", help="fit TF-IDF baseline")
    sp.set_defaults(func=cmd_train_baseline)

    sp = sub.add_parser("train", help="fine-tune transformer classifier")
    sp.add_argument("--limit", type=int, default=None, help="cap #train rows (debug)")
    sp.set_defaults(func=cmd_train)

    sp = sub.add_parser("train-ranker", help="fine-tune ranking models")
    sp.add_argument("--cross", action="store_true", help="also fine-tune the cross-encoder")
    sp.add_argument("--limit", type=int, default=None)
    sp.set_defaults(func=cmd_train_ranker)

    sp = sub.add_parser("tune", help="hyperparameter tuning")
    sp.add_argument("--target", choices=["baseline", "transformer"], default="baseline")
    sp.add_argument("--n-iter", type=int, default=20)
    sp.add_argument("--n-trials", type=int, default=6)
    sp.set_defaults(func=cmd_tune)

    sp = sub.add_parser("evaluate", help="baseline vs transformer comparison")
    sp.add_argument("--split", choices=["train", "val", "test"], default="test")
    sp.set_defaults(func=cmd_evaluate)

    sp = sub.add_parser("error-analysis", help="privacy-preserving error analysis")
    sp.add_argument("--split", default="test")
    sp.set_defaults(func=cmd_error_analysis)

    sp = sub.add_parser("fairness", help="fairness slice evaluation")
    sp.add_argument("--split", default="test")
    sp.set_defaults(func=cmd_fairness)

    sp = sub.add_parser("benchmark", help="latency benchmark p50/p95/p99")
    sp.add_argument("--n", type=int, default=200)
    sp.add_argument("--warmup", type=int, default=10)
    sp.set_defaults(func=cmd_benchmark)

    sp = sub.add_parser("screen", help="run the agent on one resume")
    sp.add_argument("--resume", required=True)
    sp.add_argument("--jd", default=None)
    sp.add_argument("--bias-blind", action="store_true")
    sp.set_defaults(func=cmd_screen)

    sp = sub.add_parser("match", help="rank a folder of resumes vs a JD")
    sp.add_argument("--resumes", required=True, help="folder of resume files")
    sp.add_argument("--jd", required=True, help="job description text file")
    sp.add_argument("--top-k", type=int, default=10)
    sp.set_defaults(func=cmd_match)

    sp = sub.add_parser("demo-agent", help="run the agent on built-in samples")
    sp.set_defaults(func=cmd_demo_agent)

    sp = sub.add_parser("serve", help="start the FastAPI server")
    sp.add_argument("--host", default="0.0.0.0")
    sp.add_argument("--port", type=int, default=8000)
    sp.set_defaults(func=cmd_serve)

    sp = sub.add_parser("monitor", help="monitoring report from prediction logs")
    sp.add_argument("--log", default=None)
    sp.set_defaults(func=cmd_monitor)

    sp = sub.add_parser("generate-report", help="generate the PDF report")
    sp.add_argument("--title", default="Resume Screening & Ranking System")
    sp.add_argument("--author", default="Le Dinh Minh Quan")
    sp.set_defaults(func=cmd_generate_report)

    sp = sub.add_parser("generate-slides", help="generate the PPTX slide deck")
    sp.add_argument("--title", default="Resume Screening & Ranking System")
    sp.add_argument("--author", default="Le Dinh Minh Quan")
    sp.set_defaults(func=cmd_generate_slides)

    sp = sub.add_parser("autopilot", help="one-button: train -> eval -> analysis -> report+slides")
    sp.add_argument("--title", default="Resume Screening & Ranking System")
    sp.add_argument("--author", default="Le Dinh Minh Quan")
    sp.add_argument("--tune", action="store_true")
    sp.add_argument("--no-train", action="store_true")
    sp.add_argument("--limit", type=int, default=None)
    sp.set_defaults(func=cmd_autopilot)

    sp = sub.add_parser("grade", help="rubric completeness self-check")
    sp.add_argument("--repo", default=None)
    sp.set_defaults(func=cmd_grade)

    return p


def main(argv: Optional[list] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())

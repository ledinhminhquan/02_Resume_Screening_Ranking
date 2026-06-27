# Project Management & Teamwork

**Project:** Resume Screening & Ranking System (Project #2)
**Author:** Le Dinh Minh Quan (23127460) · Package: `resume_screener`
**Status:** Solo project with **simulated** team roles · **Date:** 2026-06-26

This document covers assignment §10 (project management and teamwork). The system is built by one engineer, but it is *planned and reasoned about* as if delivered by a five-person cross-functional team. Throughout, role names (Data Eng, ML Eng, Backend, MLOps, PM) denote **hats worn by the same author**, not separate people. The point of the exercise is to show that the architecture decomposes cleanly along real team boundaries and that the plan would survive contact with a real organization.

---

## 1. Delivery Plan (Phased Timeline)

The project runs over **7 weeks** (with an optional 8th buffer week). Phases overlap deliberately: data preparation continues while the baseline is being built, and documentation is written continuously rather than bolted on at the end. The headline metric gating each modelling phase is **macro-F1** (the classification datasets are imbalanced — `No Fit` is ≈50% of the fit-task train split — so accuracy is explicitly *not* the gate).

| Wk | Phase | Primary owner | Key deliverables | Exit gate |
|----|-------|---------------|------------------|-----------|
| 1 | **Scoping & design** | PM + ML Eng | DESIGN_BRIEF.md (verified ids/licenses), repo skeleton, success metrics, risk register v1 | Brief approved; every dataset/model id verified live on HF Hub |
| 1–2 | **Data engineering** | Data Eng | `download_data.py`, `prepare_splits.py` (seed=42, stratified 80/10/10 + 5-fold CV), DATA_CARD.md, ≤5 synthetic fixtures for CI | Splits reproducible; no large data committed (`data/.gitignore = *`) |
| 2–3 | **Baselines (the floor)** | ML Eng | TF-IDF + LogisticRegression / LinearSVC; cosine retrieval on `all-mpnet-base-v2` + `ms-marco-MiniLM-L6-v2` | Baseline macro-F1 + ranking NDCG@10 recorded as the bar to beat |
| 3–5 | **Fine-tuning (H100 Colab)** | ML Eng | ModernBERT-base→large 24-class + 3-class fit head; `bge-base` bi-encoder (MNRL + hard negatives); `bge-reranker-v2-m3` cross-encoder | Transformer **beats TF-IDF floor by a meaningful margin**; 5-fold mean ± std reported |
| 4–6 | **Agent & pipeline** | ML Eng + Backend | `AgentState`, 5 tools, Rule + LLM orchestrators, 3 decision points, decision policy (SHORTLIST/REVIEW/REJECT/CLARIFY) | Rule path runs end-to-end on CPU, zero paid API; LLM brain is drop-in |
| 5–7 | **API & UI** | Backend | FastAPI (`/health /parse /classify /match /screen /batch /metrics`), Gradio 2-tab demo, model singletons, `model_versions` echoed | `/screen` ~150–350 ms CPU; `/match` 100 resumes ~2–5 s |
| 6–7 | **Evaluation & error analysis** | ML Eng + PM | Baseline-vs-tuned tables, confusion matrix, length-stratified slices, SHAP, ranking failure review, fairness/adverse-impact audit | All §6 metrics filled; CLARIFY triggers manually audited |
| 6–7 | **MLOps & deploy** | MLOps | Dockerfile, HF Space (port 7860), revision-SHA-pinned weights, versioned thresholds (`policy@1.1`), `/metrics` Prometheus | Cold start offline-fast; rollback = config change, not redeploy |
| 7 (8) | **Docs & report** | PM | MODEL_CARD.md, README, 10–15 pp PDF report, this plan | Report complete; reproducible from a clean clone |

### Gantt (ASCII)

```
Week          1     2     3     4     5     6     7    (8)
Scoping/design ███
Data eng       ████████
Baselines            ██████
Fine-tune                  ██████████████
Agent/pipeline             ████████████████
API/UI                           ████████████████
Eval/error                             ████████████
MLOps/deploy                                 ████████
Docs/report    ·····continuous·····················███████
```

Documentation (`·`) is a continuous thread, not a final-week scramble — every module ships with its card/README in the same PR.

---

## 2. Task Breakdown by Simulated Role

Five roles map onto the repo's module boundaries (`src/resume_screener/`). The clean mapping is itself evidence of a sound architecture: each role owns a directory and a contract, not a tangle.

| Role | Owns (modules) | Core responsibilities | Interface it must honour |
|------|----------------|------------------------|--------------------------|
| **Data Engineer** | `scripts/`, `parsing/` | Dataset download (`opensporks/resumes`, `cnamuangtoun/resume-job-description-fit`, `jjzha/skillspan`), stratified splits (seed=42), parsing (PyMuPDF→pdfplumber→Tesseract), skill gazetteer build | Clean text + reproducible parquet/JSONL into `data/`; never "name = first line" |
| **ML Engineer** | `models/`, `ranking/`, notebooks | Classifier (ModernBERT), bi-encoder/cross-encoder training, skill extractor wiring, class-weighted loss, 5-fold CV, error analysis | Versioned model artifacts in `models/<name>/<version>/`; uniform tool `run()` outputs |
| **Backend Engineer** | `api/`, `ui/`, `agent/` | FastAPI endpoints, Gradio demo, agent orchestration, batch worker, request tracing (`X-Request-ID`) | JSON in/out, `{detail, code}` errors, `model_versions` in every response |
| **MLOps Engineer** | `Dockerfile`, registry, `/metrics`, CI | Image bake (revision-SHA pins), HF Space deploy, model registry/versioning, Prometheus metrics, canary/shadow routing | Deterministic builds; rollback via `MODEL_CONFIG` env, no redeploy |
| **Project Manager** | `docs/`, planning, governance | Scope, timeline, risk register, metric sign-off, data governance, fairness gating, report | Exit gates enforced; business + adverse-impact metrics tracked |

**Cross-cutting concerns** (`privacy/`) — Presidio redaction, bias-blind scoring — are co-owned by Backend (enforcement point) and PM (policy owner), because hiring is **EU-AI-Act high-risk** and PII handling is a governance decision, not just an engineering one.

### RACI for the load-bearing decisions

| Decision | R | A | C | I |
|----------|---|---|---|---|
| Choose primary classifier (ModernBERT vs DeBERTa) | ML Eng | PM | Backend | MLOps |
| Fusion weights `0.5·sem + 0.4·skill + 0.1·exp` | ML Eng | ML Eng | PM | Backend |
| Decision thresholds (`policy@1.1`) | ML Eng | PM | Backend | MLOps |
| Ship dataset 1.2 (undeclared license) downstream | PM | PM | ML Eng | — |
| Deployment target / cold-start strategy | MLOps | MLOps | Backend | PM |

---

## 3. Risk Register

Risks are scored **L**ikelihood × **I**mpact (Low/Med/High). Technical fallbacks are drawn directly from the verified design brief; people/process risks are added because they dominate in a *real* team.

| # | Risk | L | I | Owner | Mitigation / fallback |
|---|------|---|---|-------|------------------------|
| R1 | **Dataset 1.2 has no declared license** | H | H | PM | Research/fine-tune only; **flag before any redistribution or production**. Fallback: weak-supervised fit labels from category overlap + cross-encoder, or retrieval-only on unlabeled Kaggle pairs |
| R2 | `opensporks/resumes` unavailable | L | M | Data Eng | `Divyaamith/Kaggle-Resume` → `brackozi/Resume` (MIT smoke-test); avoid malformed `Saba06huggingface/resume_dataset` |
| R3 | Long resumes exceed 512-token cap | M | H | ML Eng | ModernBERT native 4096 ctx (cap at 95th pct); else chunk+pool / hierarchical — **never naive-truncate** (resumes back-load skills) |
| R4 | Overfitting on ~2,484 rows | H | M | ML Eng | Mild combined regularizers (weight decay, label smoothing 0.1, freeze bottom 6 layers), early stop (patience 3), 5-fold CV, class weights |
| R5 | Class imbalance (`No Fit` ≈50%) | H | M | ML Eng | Class-weighted loss; headline = macro-F1, never accuracy |
| R6 | Neural classifier breaks 350 ms CPU target | M | M | MLOps | ONNX/int8, ModernBERT-base, or GPU serving; TF-IDF floor always meets target |
| R7 | Colab disconnects mid-training | H | L | ML Eng | Checkpoints on Drive + `get_last_checkpoint` resume; `save_total_limit=2` |
| R8 | **PyMuPDF AGPL-3.0** in closed distribution | L | M | Data Eng | pdfplumber (MIT-friendly) as primary extractor in any closed build |
| R9 | **PII / fairness exposure** (high-risk domain) | M | H | PM | Presidio redaction, bias-blind scoring, Fairlearn adverse-impact audit, human-in-the-loop (never auto-reject), local-LLM (Ollama) path |
| R10 | Skill synonym mismatch (ReactJS vs React) | M | M | ML Eng | ESCO/SkillNER canonicalization + semantic match, not substring |
| R11 | **Single-person bus factor** (solo project) | H | H | PM | Everything in git, reproducible from clean clone, cards + this plan; verified-id discipline so a successor can rebuild |
| R12 | Scope creep (gold-plating the agent) | M | M | PM | Strict §6.3 rollout order; LLM brain + GPU classifier are opt-in, not blocking |

---

## 4. Reflection: Scaling to a Real Team

The solo build deliberately leaves seams along which a real team would split. What changes when five people replace one:

**CI/CD.** Today the gate is "runs on my machine + a clean clone." In a team, every PR triggers lint, type-check, unit tests on the synthetic fixtures, and a smoke run of `/screen`. Model-touching PRs additionally run a fast eval slice and **fail the build if macro-F1 regresses** beyond a tolerance — the metric becomes a CI assertion, not a notebook footnote. The Docker image builds and the HF Space deploys only from `main` after green CI, with weights pinned to revision SHAs so builds stay deterministic.

**Code review.** Solo, "review" is self-discipline plus this plan. With a team, the role/module map in §2 becomes the reviewer assignment: the bi-encoder loss function is reviewed by an ML Eng, the FastAPI error contract by Backend, the Dockerfile by MLOps. The uniform tool contract (`run(**kwargs) -> dict`, declares `version`, never raises past the orchestrator) is exactly the kind of interface that makes independent review tractable — you can review a tool without understanding the whole pipeline.

**Experiment tracking.** The brief already mandates fixed seeds and MLflow/W&B logging; solo, this is a convenience. In a team it is the *shared source of truth* — every fine-tune run logs hyperparameters, the 5-fold mean ± std, and the artifact hash, so two ML Engineers don't silently train against different splits. The model registry (`models/<name>/<version>/`) plus `MODEL_CONFIG` selection means promotion is a tracked, reviewable config change, and shadow/canary routing lets the team compare action distributions of `matcher@next` before promoting.

**On-call & operations.** The `/health` (readiness + loaded `model_versions`), `/metrics` (Prometheus p50/p95, error counts), and `X-Request-ID` tracing exist so that *someone other than the author* can diagnose a 2 a.m. latency spike. Rollback is a `MODEL_CONFIG` flip, not a redeploy — the property that makes on-call survivable. A real rotation would add alerting thresholds on the latency targets (§4.6) and an error-budget policy.

**Data governance.** This is where a solo project most underweights the real cost. In a team, the PM-owned governance layer is non-negotiable: the undeclared-license dataset (R1) gets a legal sign-off before it leaves research; Presidio redaction and bias-blind scoring are enforced by tests, not goodwill; consent/retention/auto-delete and audit logs are auditable; and the Fairlearn adverse-impact ratio becomes a **gating release metric** because hiring is EU-AI-Act high-risk. Human-in-the-loop (the agent never auto-rejects irreversibly) is the governance backstop that lets the system ship at all.

**Bus factor.** The biggest real-team gain is redundancy. The solo build mitigates R11 by making everything reproducible and documented to the verified ids — a deliberate investment so the architecture, not the author, is the deliverable.

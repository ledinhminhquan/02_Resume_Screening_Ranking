# Resume Screening & Ranking System

An **end-to-end, production-oriented, agentic NLP system** that screens and ranks
candidate resumes against a job description. Built for the *NLP in Industry* final
assignment (Project #2) and engineered as if it were going into production.

> **Pipeline:** `parse → classify → extract skills → rank vs JD → gap analysis → decide`
> wrapped in a deterministic **agent** (with an optional LLM brain) that produces an
> auditable SHORTLIST / REVIEW / REJECT / CLARIFY decision.

It runs **fully on CPU with zero paid APIs** (TF-IDF baseline + gazetteer + a small
sentence-transformer + rule-based agent) and transparently upgrades to fine-tuned
**ModernBERT** + **BGE** models and an LLM orchestrator when those are available.

---

## ✨ Highlights

| Requirement (assignment) | How this project delivers it |
|---|---|
| Trainable NLP model + baseline | ModernBERT classifier vs **TF-IDF + LogisticRegression** baseline, macro-F1 |
| Hyperparameter tuning | `RandomizedSearchCV` (baseline) + optional **Optuna** sweep (transformer) |
| Deployment | **FastAPI** REST API + **Gradio** demo + **CLI** + batch worker + Docker/HF Space |
| Agentic AI component | 5-tool state-machine agent, 3 decision points, rule **or** LLM brain, full audit trace |
| Continual learning & monitoring | prediction logs + drift report (PSI) + retraining strategy |
| Data privacy & robustness | PII redaction, bias-blind scoring, graceful degradation, OOD handling |
| Ethics & fairness | counterfactual name-swap test, adverse-impact ratio, human-in-the-loop |
| Reproducible repo | `src/ data/ models/ configs/ tests/ docs/`, Docker, `requirements.txt`, CI |
| Auto report + slides | one-button **autopilot** generates `report.pdf` + `slides.pptx` |

---

## 🗂️ Repository structure

```
02_Resume_Screening_Ranking/
├── src/resume_screener/
│   ├── config.py            # typed config + YAML loader (single source of truth)
│   ├── cli.py               # `resume-screener` entrypoint (all commands)
│   ├── logging_utils.py     # logging + PII redaction + JSONL run logger
│   ├── data/                # dataset loading, cleaning, resume parsing, PII, samples
│   ├── models/              # classifier, TF-IDF baseline, ranker, skill extractor, registry
│   ├── training/            # train classifier/ranker, tune, evaluate
│   ├── agent/               # state, tools, policy, orchestrators, screening agent
│   ├── api/                 # FastAPI app, schemas, Gradio UI, combined app
│   ├── analysis/            # error analysis, fairness, latency benchmark
│   ├── autoreport/          # charts + PDF report + PPTX slides
│   ├── monitoring/          # prediction-log aggregation + drift report
│   ├── automation/          # one-button autopilot
│   └── grading/             # rubric completeness self-check
├── configs/                 # train.yaml, infer.yaml, agent_policy.yaml, fairness_slices.yaml
├── data/                    # download scripts (NO large data committed)
├── models/                  # trained checkpoints (NOT committed)
├── tests/                   # pytest (CPU-only, no heavy deps required)
├── docs/                    # all assignment documents (problem/data/model/ethics/…)
├── notebooks/               # H100 Colab training notebook
├── app/                     # local Gradio launcher
├── deploy/                  # Hugging Face Space deployment guide
├── scripts/                 # shell helpers
├── sample_data/             # small synthetic resumes + JD (committed, safe)
├── Dockerfile · docker-compose.yml · Makefile
├── pyproject.toml · requirements.txt · requirements_colab.txt
└── README.md
```

---

## 📚 Data & models (all verified, public)

| Stage | Dataset (HF) | License | Model (HF) | License |
|---|---|---|---|---|
| Resume → category (24 cls) | [`opensporks/resumes`](https://huggingface.co/datasets/opensporks/resumes) (2,484) | CC0-1.0 | `answerdotai/ModernBERT-base` (default) / `-large` | Apache-2.0 |
| Baseline classifier | — | — | **TF-IDF + LogisticRegression** | — |
| Resume ↔ JD fit (3 cls) | [`cnamuangtoun/resume-job-description-fit`](https://huggingface.co/datasets/cnamuangtoun/resume-job-description-fit) (8,725) | ⚠️ undeclared* | bi-encoder `BAAI/bge-base-en-v1.5` | MIT |
| Reranking | — | — | cross-encoder `BAAI/bge-reranker-v2-m3` | Apache-2.0 |
| Skill extraction | [`jjzha/skillspan`](https://huggingface.co/datasets/jjzha/skillspan) | CC-BY-4.0 | `jjzha/jobbert_skill_extraction` | — |

\* The fit dataset has **no declared license** — used here for research/fine-tuning
only; clear before any redistribution/production use. See
[`docs/data_description.md`](docs/data_description.md). **No large data is committed**;
download with `resume-screener data --task all`.

---

## 🚀 Quickstart (local)

```bash
# 1) Environment + install
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .

# 2) Try the agent immediately on the committed synthetic samples (no download needed)
resume-screener demo-agent --config configs/infer.yaml
resume-screener screen --resume sample_data/resume_strong.txt --jd sample_data/job_description.txt
resume-screener match  --resumes sample_data --jd sample_data/job_description.txt

# 3) Launch the demo UI (http://localhost:7860)
python app/gradio_app.py
```

### Train (local)

```bash
resume-screener data --task all                      # download + prepare datasets
resume-screener train-baseline --config configs/train.yaml
resume-screener train          --config configs/train.yaml      # fine-tune ModernBERT
resume-screener evaluate       --config configs/train.yaml --split test
```

### Serve the REST API

```bash
resume-screener serve --config configs/infer.yaml --host 0.0.0.0 --port 8000
# open http://localhost:8000/docs
```

```bash
# classify a resume
curl -X POST http://localhost:8000/classify \
  -H "Content-Type: application/json" \
  -d '{"text":"Machine learning engineer with PyTorch and AWS experience."}'

# rank candidates against a JD
curl -X POST http://localhost:8000/match \
  -H "Content-Type: application/json" \
  -d '{"jd_text":"ML engineer, Python, PyTorch, AWS","resumes":[{"id":"a","text":"..."}],"top_k":5}'
```

---

## 🖥️ Train on Google Colab (H100 / flexible GPU) — the easy path

The whole training pipeline is packaged into a **one-button autopilot notebook**:
[`notebooks/Resume_Screener_Colab_Training_H100_AUTOPILOT.ipynb`](notebooks/Resume_Screener_Colab_Training_H100_AUTOPILOT.ipynb).

It auto-detects the GPU (H100 / A100 / L4 / T4), redirects HF caches + checkpoints to
Google Drive (so it **survives disconnects and resumes**), installs Colab-safe deps
(never touches torch), fine-tunes the classifier with the anti-overfitting recipe,
evaluates vs the baseline, runs analysis, and **auto-generates the report + slides**.

See **[`notebooks/COLAB_GUIDE.md`](notebooks/COLAB_GUIDE.md)** for the exact Drive
folder layout, what to upload, and how to test the trained model afterwards.

---

## 🤖 Agentic component

The agent is a **deterministic state machine with an optional LLM brain**. Five tools
(`parser`, `classifier`, `skill_extractor`, `matcher`, `gap_analysis`) share a uniform
`run()→dict` contract and never crash the pipeline; every call is timed and recorded in
an audit `trace`. Three decision points act on the model's own intermediate outputs:

1. **Route** — category + confidence select the matching-weight profile.
2. **Decide** — branch on score / confidence / gap severity → SHORTLIST / REVIEW / REJECT.
3. **Clarify** — generate targeted questions when the agent is uncertain.

Switch brains with one config flag (`agent.orchestrator: rule | llm`). The LLM brain
(`anthropic`) **always validates its output and falls back to rules** on any error, so
enabling it can only enrich, never break, the system. Full design + worked example:
[`docs/agent_architecture.md`](docs/agent_architecture.md).

---

## 🧰 One-button autopilot (report + slides)

```bash
resume-screener autopilot --config configs/train.yaml \
  --title "Resume Screening & Ranking System" --author "Le Dinh Minh Quan"
```

Runs train → evaluate → benchmark → error analysis → fairness → **generates
`report.pdf` + `slides.pptx`** and a `submission_bundle.zip` under
`artifacts/submission/submission-<timestamp>/`, plus a `grading_checklist.json`.

---

## 🧪 Tests

```bash
pytest -q          # CPU-only; exercises the graceful-degradation path (no GPU/torch needed)
```

---

## 📖 Documentation (assignment deliverables)

| Document | File |
|---|---|
| Problem Definition | [docs/problem_definition.md](docs/problem_definition.md) |
| Data Description | [docs/data_description.md](docs/data_description.md) |
| Model Selection & Optimization | [docs/model_selection.md](docs/model_selection.md) |
| Deployment | [docs/deployment.md](docs/deployment.md) |
| Agentic AI Component | [docs/agent_architecture.md](docs/agent_architecture.md) |
| Continual Learning & Monitoring | [docs/continual_learning_monitoring.md](docs/continual_learning_monitoring.md) |
| Data Privacy & Robustness | [docs/privacy_robustness.md](docs/privacy_robustness.md) |
| Project Plan & Teamwork | [docs/project_plan.md](docs/project_plan.md) |
| Ethics & Responsible AI | [docs/ethics_statement.md](docs/ethics_statement.md) |
| System Architecture | [docs/architecture.md](docs/architecture.md) |
| Fairness Evaluation | [docs/fairness_evaluation.md](docs/fairness_evaluation.md) |
| Model Card / Data Card | [docs/model_card.md](docs/model_card.md) · [docs/data_card.md](docs/data_card.md) |
| Slide outline | [docs/slide_deck_outline.md](docs/slide_deck_outline.md) |

---

## 🚢 Deployment

* **Docker:** `docker compose up --build` → API + UI on port 7860.
* **Hugging Face Space (Docker SDK):** see [deploy/README_HF_SPACE.md](deploy/README_HF_SPACE.md).
* **Endpoints:** `/health`, `/parse`, `/classify`, `/match`, `/screen`, `/batch`, `/metrics`.

---

## ⚖️ Responsible use

Hiring is a **high-risk** use of AI (EU AI Act). This system is **decision-support,
human-in-the-loop** — it never auto-rejects on demographic proxies, supports
**bias-blind scoring**, redacts PII, and cites evidence for every decision. See
[docs/ethics_statement.md](docs/ethics_statement.md) and
[docs/privacy_robustness.md](docs/privacy_robustness.md).

## License

MIT (project code) — see [LICENSE](LICENSE). Datasets/models keep their own licenses.

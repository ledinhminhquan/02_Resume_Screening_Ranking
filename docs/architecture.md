# System Architecture

**Project:** Resume Screening & Ranking System (Project #2)
**Author:** Le Dinh Minh Quan (23127460) · **Package:** `resume_screener`
**Status:** Approved for implementation · **Date:** 2026-06-26

This document describes the runtime and offline architecture of the system: the component graph, the three data-flow regimes (training, inference, batch), the model registry and artifact layout, the configuration system, and the mapping from logical components onto the `src/resume_screener` Python package.

---

## 1. Architectural Overview

The system is a **recruiter-facing** engine that ranks N candidate resumes against one job description (JD). It is built as a layered architecture with a single agentic spine — **parse → classify → extract skills → rank vs JD → gap analysis → decide** — wrapped in a deterministic state machine. Two design invariants drive every decision:

1. **Zero paid API by default, CPU-runnable.** The default deployment runs the full pipeline with a rule-based agent brain and no external calls. The Anthropic LLM brain and a GPU classifier are opt-in upgrades, not dependencies.
2. **Every output is traceable.** A single mutable `AgentState` is threaded through all stages, serialized, and returned as an audit trail. `model_versions` are echoed in every response.

### 1.1 Component Diagram

```mermaid
flowchart TB
    subgraph UI["UI Layer"]
        GR["Gradio Demo<br/>(2 tabs: Single screen / Batch rank)<br/>port 7860"]
    end

    subgraph API["API Layer — FastAPI"]
        EP["/health /parse /classify<br/>/match /screen /batch /metrics"]
        BW["Batch Worker<br/>(BackgroundTasks → Redis/RQ)"]
    end

    subgraph AGENT["Agent Layer — deterministic state machine"]
        ORCH["Orchestrator<br/>RuleOrchestrator (default) | LLMOrchestrator"]
        STATE["AgentState (mutable, serializable)"]
        POLICY["DecisionPolicy (versioned thresholds)"]
        TOOLS["5 Tools: Parser · Classifier ·<br/>SkillExtractor · Matcher · GapAnalysis"]
    end

    subgraph MODELS["Model Layer (singletons)"]
        CLS["Classifier<br/>ModernBERT-base/large · DeBERTa · TF-IDF+LogReg"]
        BI["Bi-encoder<br/>bge-base-en-v1.5"]
        CE["Cross-encoder<br/>bge-reranker-v2-m3 / MiniLM-L6"]
        SK["Skill extractor<br/>jobbert_skill + jobbert_knowledge + gazetteer"]
    end

    subgraph RANK["Ranking Subsystem"]
        FAISS["FAISS ANN index<br/>(JD→resume top-K≈100)"]
        FUSE["Score fusion<br/>0.5·sem + 0.4·skill + 0.1·exp"]
    end

    subgraph PARSE["Parsing Subsystem"]
        PDF["PyMuPDF / pdfplumber"]
        DOCX["python-docx"]
        OCR["Tesseract OCR fallback"]
    end

    subgraph PRIV["Privacy Layer"]
        RED["Presidio redaction · bias-blind mode"]
    end

    subgraph STORE["Storage"]
        REG["Model registry<br/>models/&lt;name&gt;/&lt;version&gt;/"]
        DATA["data/ (gitignored)"]
        IDX["FAISS index + embedding cache"]
        JOBS["batch job store"]
    end

    subgraph MON["Monitoring"]
        PROM["Prometheus /metrics<br/>p50/p95 latency · errors · counts"]
    end

    GR --> EP
    EP --> ORCH
    BW --> ORCH
    ORCH --> STATE
    ORCH --> POLICY
    ORCH --> TOOLS
    TOOLS --> PARSE
    TOOLS --> CLS
    TOOLS --> SK
    TOOLS --> RANK
    RANK --> BI
    RANK --> CE
    RANK --> FAISS
    RANK --> FUSE
    PARSE --> PRIV
    PRIV --> RED
    MODELS --> REG
    RANK --> IDX
    BW --> JOBS
    EP --> PROM
    CLS -.loaded from.-> REG
    BI -.loaded from.-> REG
    CE -.loaded from.-> REG
    SK -.loaded from.-> REG
```

---

## 2. Component Responsibilities

| Component | Module (`src/resume_screener/…`) | Responsibility | Key tech / model |
|---|---|---|---|
| **Parser** | `parsing/` | bytes → clean text + section spans; route by file type; OCR fallback | PyMuPDF / pdfplumber / python-docx / Tesseract |
| **Classifier** | `models/` | text → job category (24-cls) + confidence; 3-cls fit head | ModernBERT-base/large; DeBERTa-v3; TF-IDF+LogReg floor |
| **Skill extractor** | `models/` | text → skills + spans, canonicalized to ESCO/O*NET | jobbert_skill + jobbert_knowledge + spaCy gazetteer |
| **Bi-encoder** | `models/`, `ranking/` | embed resumes & JD for ANN retrieval | bge-base-en-v1.5 (109.5M, MIT) |
| **Cross-encoder** | `models/`, `ranking/` | rerank top-K candidate pairs | bge-reranker-v2-m3 (567.8M) / MiniLM-L6 (light) |
| **FAISS index** | `ranking/` | ANN top-K≈100 over resume embeddings | FAISS + score fusion |
| **Matcher** | `agent/` (tool), `ranking/` | resume × JD → fused score + components + evidence | retrieve→rerank + `0.5·sem+0.4·skill+0.1·exp` |
| **Gap analysis** | `agent/` (tool) | JD required vs resume present → gaps + severity | rule-based set diff over canonical skills |
| **Orchestrator** | `agent/` | thread `AgentState`, run tools, apply 3 decision points | RuleOrchestrator (default) / LLMOrchestrator |
| **DecisionPolicy** | `agent/` | (score, confidence, gaps) → SHORTLIST/REVIEW/REJECT/CLARIFY | versioned thresholds (`policy@1.1`) |
| **API** | `api/` | REST endpoints, schemas, singletons, batch worker | FastAPI + Pydantic |
| **UI** | `ui/` | recruiter demo: single screen + batch rank | Gradio (port 7860) |
| **Privacy** | `privacy/` | PII redaction, bias-blind scoring | Presidio; strip name/gender/age/school |
| **Monitoring** | `api/` (`/metrics`) | latency, error, request metrics | Prometheus |
| **Registry/Storage** | `models/` dir, `data/` dir | versioned weights, datasets, FAISS index, jobs | filesystem registry (gitignored) |

### 2.1 The Five Tools

All tools share a uniform contract `run(**kwargs) -> dict`, each declares a `version`, and **none raises past the orchestrator** — errors are captured into a `ToolTrace` with latency. This makes the agent loop crash-safe and fully auditable.

| Tool | Input → Output |
|---|---|
| `ParserTool` | file bytes → text (fail → CLARIFY, stop) |
| `ClassifierTool` | text → category + confidence (router signal) |
| `SkillExtractorTool` | text → skills + spans (run on both resume and JD) |
| `MatcherTool` | resume × JD → score + components + evidence |
| `GapAnalysisTool` | required vs present → gaps + severity |

---

## 3. Data-Flow Regimes

The system has three distinct data-flow paths. Training is **offline** (H100 Colab, notebooks); inference and batch are **online** (CPU-runnable service).

### 3.1 Training Flow (offline — H100 Colab)

```
HF Hub datasets ──> scripts/download_data.py ──> data/ (parquet/JSONL, gitignored)
                                                    │
                          scripts/prepare_splits.py │ (seed=42, stratified 80/10/10)
                                                    ▼
        ┌──────────────────────────────────────────────────────────────┐
        │ notebooks/train_classifier_h100.ipynb                         │
        │   opensporks/resumes (2,484 rows, 24 cls)                     │
        │   cnamuangtoun/...fit (train 6,241 / test 1,884, 3 cls)       │
        │   → ModernBERT-large, bf16, macro-F1, 5-fold CV               │
        ├──────────────────────────────────────────────────────────────┤
        │ notebooks/train_ranker_h100.ipynb                            │
        │   bi-encoder: MultipleNegativesRankingLoss + hard negatives   │
        │   cross-encoder: BinaryCrossEntropyLoss on (resume,JD) pairs  │
        └──────────────────────────────────────────────────────────────┘
                                                    │ best checkpoint
                                                    ▼
                       models/<name>/<version>/ (registry, semver-pinned)
```

- Datasets are never committed; `data/.gitignore = *` keeps only ≤5 synthetic samples for CI.
- Headline metric is **macro-F1** (datasets are imbalanced — `No Fit` ≈ 50% of the fit set). Reported as stratified 5-fold mean ± std.
- Checkpoints live on Drive with `get_last_checkpoint` resume to survive Colab disconnects.
- `scripts/build_skill_gazetteer.py` builds the ESCO/O*NET gazetteer offline (no GPU, no training).

### 3.2 Inference Flow (online — `/screen`, single resume)

```
file + jd_text
   │
   ▼
ParserTool ──(empty)──> CLARIFY (stop)
   │ text
   ▼
[Privacy] Presidio redaction · bias-blind strip
   │
   ▼
ClassifierTool ──> (category, confidence) ── DECISION POINT 1: route
   │                                          (select matcher weights + gazetteer)
   ▼
SkillExtractorTool (resume) + SkillExtractorTool (JD → req/pref)
   │
   ▼
MatcherTool: bge-base encode → (single resume, skip FAISS) → bge-reranker score
   │  fused = 0.5·semantic + 0.4·skill_overlap + 0.1·experience
   ▼
GapAnalysisTool: jd_required − resume_present → gaps + severity
   │
   ▼
DecisionPolicy ── DECISION POINT 2 ──> SHORTLIST | REVIEW | REJECT | CLARIFY
   │
   ▼ (if uncertain) DECISION POINT 3 ──> clarifying_questions
   ▼
AgentState  (action, score, confidence, category, route, skills,
             gaps, rationale, clarifying_questions, trace, model_versions)
```

Decision policy (deterministic, thresholds are versioned config):

```
if not parsed_ok or text too short              -> CLARIFY (re-upload)
elif overall_confidence < CONF_LOW              -> CLARIFY (targeted questions)
elif score >= SHORTLIST_HI and no critical gaps -> SHORTLIST
elif score < REJECT_LO                          -> REJECT
else                                            -> REVIEW (human-in-the-loop)
```

Target latency for `/screen` end-to-end on CPU: **~150–350 ms**.

### 3.3 Batch / Ranking Flow (online — `/match` and `/batch`, N resumes vs one JD)

```
jd_text + resumes[N]
   │
   ├─ JD embedded once (bge-base)  + jd_skills extracted once
   │
   ▼
parse all ──> collect texts ──> ONE batched encode(texts, batch_size=64)
   │
   ▼
FAISS ANN retrieve top-K≈100  ──>  bge-reranker-v2-m3 reranks top-K
   │
   ▼
score fusion + gap analysis per candidate
   │
   ▼
sorted ranking[{id, score, rank, components, matched_skills, evidence}]  + top-10
```

- `/match` is synchronous (batch rank, returns sorted ranking). Target: **~2–5 s for 100 resumes** via batched encode (10–50× faster than per-resume on CPU).
- `/batch` is asynchronous: returns `202 {job_id, status, count}`; results polled via `GET /batch/{job_id}/result`. In-process `BackgroundTasks` for small/medium volume; scale-out via Redis/RQ or Celery, idempotent per `resume_id`.
- The **throughput lever** is one batched `encoder.encode()` over collected texts, plus an LRU cache on file-hash parses and text-hash embeddings, plus precomputed JD embeddings in FAISS.

---

## 4. Model Registry & Artifact Layout

The registry is a filesystem convention: weights live under `models/<name>/<version>/` (gitignored), pinned to `name@semver`. The active set is selected by configuration, so **rollback is a config change, not a redeploy**.

```
models/
├── classifier/
│   ├── 1.0.0/              # ModernBERT-base (149.7M)
│   └── 1.1.0/              # ModernBERT-large (395.9M, 8192 ctx)
├── fit-classifier/
│   └── 1.0.0/              # 3-class No Fit / Potential Fit / Good Fit head
├── bi-encoder/
│   └── 1.0.0/              # bge-base-en-v1.5 (fine-tuned)
├── cross-encoder/
│   └── 1.0.0/              # bge-reranker-v2-m3  (light: ms-marco-MiniLM-L6-v2)
├── skill-extractor/
│   └── 1.0.0/              # jobbert_skill + jobbert_knowledge + gazetteer
└── registry.yaml           # name@semver → path + revision SHA + metrics
```

Each `<version>/` directory contains the HF weights/config/tokenizer pulled at a **pinned revision SHA** (not `main`) for deterministic builds, plus a small metadata file recording training metrics and `model_versions`. The registry supports **shadow/canary**: route a percentage of traffic to `matcher@next` and compare action distributions before promoting. In production, models are **baked into the Docker image** (HF Space, port 7860) so cold start is offline-fast.

---

## 5. Configuration System

Configuration is layered and env-driven, so behavior changes without code changes:

| Knob | Mechanism | Effect |
|---|---|---|
| `AGENT_BRAIN` | env (`rule` \| `llm`) | swaps RuleOrchestrator ↔ LLMOrchestrator (identical typed I/O) |
| `MODEL_CONFIG` | env → `registry.yaml` | selects active model set; enables rollback by config |
| Policy thresholds | versioned config (`policy@1.1`) | `CONF_LOW`, `SHORTLIST_HI`, `REJECT_LO` tuned without redeploy |
| Fusion weights | route-tunable config | per-category `semantic/skill/experience` weights (validated, not hand-picked) |
| Anthropic key | secret (only if `AGENT_BRAIN=llm`) | default deployment needs no secrets |
| `HF_HOME` | env | model cache location (Drive in Colab, persisted in Docker) |

The two orchestrators expose the **same three methods** (`route` / `decide` / `questions`) returning the **same typed objects**, so the LLM brain is a true drop-in. The rule brain is always present as a full fallback — the system is fully functional with zero paid API.

---

## 6. Package Module Map

| Layer | Package path | Contents |
|---|---|---|
| Parsing | `src/resume_screener/parsing/` | PyMuPDF / pdfplumber / python-docx / OCR fallback; section segmentation |
| Models | `src/resume_screener/models/` | classifier, bi-encoder, cross-encoder, skill-extractor wrappers (singletons) |
| Agent | `src/resume_screener/agent/` | `AgentState`, 5 tools, RuleOrchestrator + LLMOrchestrator, DecisionPolicy |
| Ranking | `src/resume_screener/ranking/` | retrieve-then-rerank, FAISS index, score fusion |
| API | `src/resume_screener/api/` | FastAPI app, Pydantic schemas, batch worker, `/metrics` |
| UI | `src/resume_screener/ui/` | Gradio demo (single screen + batch rank tabs) |
| Privacy | `src/resume_screener/privacy/` | Presidio redaction, bias-blind mode |
| Scripts | `scripts/` | `download_data.py`, `prepare_splits.py`, `build_skill_gazetteer.py` |
| Notebooks | `notebooks/` | `train_classifier_h100.ipynb`, `train_ranker_h100.ipynb` |

### 6.1 Process & Deployment Topology

In production the FastAPI app and the Gradio UI **share one process and port** via `gr.mount_gradio_app(fastapi_app, demo, path="/")` on a Docker HF Space (port 7860). Models are loaded **once at startup into singletons** — the single biggest latency lever. The UI either calls FastAPI over HTTP or imports the orchestrator in-process; `demo.queue(max_size=32)` provides backpressure.

```
┌───────────────────────────────────────────────┐
│  Docker container (HF Space, port 7860)        │
│  ┌─────────────┐   mount    ┌────────────────┐ │
│  │ Gradio demo │◄──────────►│ FastAPI app    │ │
│  └─────────────┘            │  + endpoints   │ │
│                             │  + /metrics    │ │
│  ┌──────────────────────────┴──────────────┐ │
│  │ Singletons: classifier · bi/cross-enc · │ │
│  │ skill extractor · FAISS index           │ │
│  └─────────────────────────────────────────┘ │
│  models/ baked in @ pinned revision SHA       │
└───────────────────────────────────────────────┘
```

---

## 7. Cross-Cutting Concerns

- **Observability.** `GET /metrics` exposes Prometheus counters and p50/p95 latency per endpoint (validated against §4.6 targets: parse 20–60 ms, SBERT encode 30–120 ms, `/screen` 150–350 ms, `/match` 100 resumes 2–5 s). Every response carries `X-Request-ID` and `model_versions`.
- **Privacy & compliance.** Hiring is high-risk under the EU AI Act. The privacy layer applies Presidio redaction before storage and before any LLM call, supports bias-blind scoring (strip name/gender/age/school), and the agent is **human-in-the-loop and never auto-rejects irreversibly** — REVIEW defers to a human.
- **Error handling.** Tools never raise past the orchestrator; failures become `ToolTrace` entries. API errors are returned as `{detail, code}` (e.g. `422 {code:"PARSE_EMPTY"}`).
- **Licensing note.** The matching dataset `cnamuangtoun/resume-job-description-fit` has **no declared license** — research/fine-tune only, flag before redistribution or production. All model licenses are MIT/Apache-2.0 with no production blockers (PyMuPDF AGPL-3.0 is swappable for pdfplumber in closed-source builds).

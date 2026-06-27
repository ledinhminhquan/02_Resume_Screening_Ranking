# Model Card (MODEL_CARD)

**Project:** Resume Screening & Ranking System (Project #2)
**Author:** Le Dinh Minh Quan (student id 23127460)
**Package:** `resume_screener`
**Date:** 2026-06-26 · **Status:** Approved for implementation
**License of this card:** documentation only — see per-component licenses below.

This card follows the Hugging Face model-card structure. It documents the **bundle of models** that together power the screening pipeline (`parse → classify → extract skills → rank vs JD → gap analysis → decide`), not a single checkpoint. Each model is a separately-licensed artifact loaded as a serving singleton; the bundle is selected by the `MODEL_CONFIG` env variable and echoed as `model_versions` in every API response.

> **Numbers convention.** Hard facts (model ids, parameter counts, context lengths, licenses, dataset row counts/splits) are **VERIFIED** against the Hugging Face Hub and the project Design Brief. All quantitative *performance* figures below are **PROJECTED TARGETS** (clearly marked `[PROJECTED]`), not measured results — final numbers are filled in after the H100 training run and the 5-fold cross-validation.

---

## 1. Model Details

### 1.1 Overview

| Stage | Model id | Params | Arch | Context | License |
|---|---|---|---|---|---|
| Resume classification (24-class) — **primary** | `answerdotai/ModernBERT-large` | 395.9M | ModernBERT encoder | 8192 | Apache-2.0 |
| Resume classification — **default/iterate** | `answerdotai/ModernBERT-base` | 149.7M | ModernBERT encoder | 8192 | Apache-2.0 |
| Classification — strong baseline | `microsoft/deberta-v3-base` | ~184M | DeBERTa-v3 | 512 | MIT |
| Classification — mandatory floor | TF-IDF + LogisticRegression | n/a | sklearn linear | n/a | BSD-3 (sklearn) |
| Fit classification (3-class) | same encoder + 3-label head | — | — | — | — |
| Retrieval (bi-encoder) | `BAAI/bge-base-en-v1.5` | 109.5M | BERT (SBERT) | 512 | MIT |
| Rerank (cross-encoder) — primary | `BAAI/bge-reranker-v2-m3` | 567.8M | XLM-RoBERTa | 8192 | Apache-2.0 |
| Rerank — light path | `cross-encoder/ms-marco-MiniLM-L6-v2` | 22.7M | MiniLM | 512 | Apache-2.0 |
| Skill extraction (skill spans) | `jjzha/jobbert_skill_extraction` | 107.7M | BERT token-class | 512 | research/attrib |
| Skill extraction (knowledge spans) | `jjzha/jobbert_knowledge_extraction` | 108M | BERT token-class | 512 | research/attrib |

All five primary ids (param counts, architecture, license) were verified live on the Hub. **No production license blocker exists in the model stack** — every model is MIT or Apache-2.0. The only license caveat in the whole system is a *dataset* (§3), not a model.

- **Developed by:** Le Dinh Minh Quan (solo project, simulated team roles).
- **Model type:** Fine-tuned transformer encoders for sequence classification + token classification, plus a fine-tuned bi-encoder/cross-encoder retrieval pair.
- **Languages:** English (resumes and job descriptions). The reranker backbone (XLM-RoBERTa) is multilingual but is fine-tuned and evaluated on English only here.
- **Finetuned from:** the base checkpoints listed above.

### 1.2 Architecture notes

- **Classifier.** ModernBERT encoder + a linear classification head. Default training `max_length=4096` (capped at the 95th-percentile resume token length, not the full 8192, to bound memory). Dynamic padding via `DataCollatorWithPadding(pad_to_multiple_of=8)`. The 8192 native context is the decisive design choice: resumes back-load skills, so the DeBERTa/512 fallback must use chunk-and-pool or hierarchical encoding rather than naive truncation.
- **Fit head.** Same encoder, a 3-label head (`No Fit` / `Potential Fit` / `Good Fit`), trained with class-weighted loss.
- **Ranker.** Two-stage retrieve-then-rerank: `bge-base-en-v1.5` embeds all resumes once → FAISS ANN top-K (≈100) → `bge-reranker-v2-m3` reranks → top-10 returned. Asymmetric search uses the BGE query prefix `"Represent this sentence for searching relevant passages:"`.
- **Skill extractor.** Two JobBERT token-classification heads (BIO) shipped pretrained as-is; optional fine-tune on `jjzha/skillspan`. A rule-based spaCy + SkillNER gazetteer layer linked to ESCO/O*NET supplies precision and canonical skill IDs.
- **Fused match score:** `score = 0.5·semantic + 0.4·skill_overlap + 0.1·experience` (route-tunable, validated weights).

### 1.3 Versioning

Each tool exposes a `version`; the orchestrator records `model_versions` into every `AgentState` and API response. The registry pins `name@semver` under `models/<name>/<version>/`. Decision thresholds are versioned config (`policy@1.1`) — rollback is a config change, not a redeploy. Weights are pulled pinned to a **revision SHA**, never `main`, for deterministic builds.

---

## 2. Intended Use

### 2.1 Intended use

- **Primary use case:** recruiter-facing screening that **ranks N candidate resumes against one job description**, returning per-candidate score, matched/missing skills, evidence, and a decision (`SHORTLIST` / `REVIEW` / `REJECT` / `CLARIFY`).
- **Intended users:** recruiters / hiring teams using the system as a **decision-support / triage assistant** with a human always in the loop.
- **Intended scope:** English-language professional resumes across the 24 occupational categories present in the training data; full-time/standard-role JD matching.

### 2.2 Out-of-scope / prohibited use

- **No autonomous, irreversible rejection.** The agent assists ranking and never auto-rejects a candidate; `REJECT` is a recommendation surfaced to a human, every decision is evidence-cited and fully traced.
- **No protected-attribute scoring.** The system must not be used to infer or score on race, gender, age, religion, disability, national origin, or proxies thereof.
- **Not validated outside English** or outside the 24 trained categories; novel occupations degrade gracefully but are unvalidated.
- **Not a compliance oracle.** EU AI Act classifies hiring as **high-risk**; deploying this system in the EU requires the operator to run conformity, transparency, and human-oversight obligations that are outside the model itself.
- **Not for redistribution of the fit dataset's labels** without first clearing the license (§3.2).

---

## 3. Training Data

| Purpose | Dataset | Rows / splits | License |
|---|---|---|---|
| 24-class classification | `opensporks/resumes` | 2,484 (single train split) | **CC0-1.0** |
| 3-class fit + ranking pairs | `cnamuangtoun/resume-job-description-fit` | train 6,241 / test 1,884 (8,725 total) | **NOT declared** ⚠️ |
| Skill extraction (BIO) | `jjzha/skillspan` | 11,542 (4,800 / 3,174 / 3,569) | **CC-BY-4.0** |

### 3.1 Classification data — `opensporks/resumes`
Columns `ID`, `Resume_str` (plain text — the training input), `Resume_html`, `Category`. 24 categories (ACCOUNTANT … TEACHER), long-tailed. Splits we create: stratified 80/10/10 (seed=42), plus stratified **5-fold CV** for the headline metric given the small size. **CC0-1.0** (public domain).

### 3.2 Fit / ranking data — `cnamuangtoun/resume-job-description-fit`
Columns `resume_text`, `job_description_text`, `label` ∈ {`No Fit`, `Potential Fit`, `Good Fit`}. Class-imbalanced (`No Fit` ≈ 50% of train) → class-weighted loss; no validation split (carve from train, seed=42). Used for (a) the 3-class fit head, (b) bi-encoder positive/hard-negative pairs, (c) cross-encoder labeled pairs.
**⚠️ License NOT declared** (auto-generated card, no license tag). **Research / fine-tuning only; must be flagged and cleared before any redistribution or production deployment.** This is the single license caveat in the entire system.

### 3.3 Skill data — `jjzha/skillspan`
Columns `tokens`, `tags_skill` (BIO), `tags_knowledge` (BIO), `source`. Drop-in for `AutoModelForTokenClassification`. Annotated on job postings (not resumes) — spans transfer well. **CC-BY-4.0** (attribution required).

### 3.4 Preprocessing
No large data committed; pulled by `scripts/download_data.py`, split reproducibly by `scripts/prepare_splits.py` (seed=42, stratified). Training applies class-weighted loss, label smoothing 0.1, and bottom-layer freezing (see §4).

---

## 4. Training Procedure (H100 Colab)

**Hardware:** Colab H100 80GB. **Serving:** CPU-runnable by default.

**Classifier (ModernBERT-large, 24-class + 3-class fit head):**

| Hyperparameter | Value |
|---|---|
| Precision | `bf16=True, tf32=True, fp16=False` |
| Effective batch | 16–32 (per-device 16, accum 1) — small batch as a regularizer |
| Epochs | 5 (early-stop, patience 3) |
| Learning rate | 2e-5, linear scheduler, `warmup_ratio=0.1` |
| Weight decay | 0.01 |
| Label smoothing | 0.1 |
| Loss | class-weighted (`compute_class_weight("balanced")`) |
| Regularization | freeze embeddings + bottom 6 layers; optional LLRD ~0.9/layer |
| Best-model metric | macro-**F1** (`greater_is_better=True`) |
| Seeds | `seed=42, data_seed=42`; stratified 5-fold CV, mean ± std |
| Attention | `flash_attention_2` → `sdpa` → `eager` fallback |

`torch_compile=False` and `gradient_checkpointing=False` (dataset too small to amortize compile warmup; enable checkpointing only on OOM). Checkpoints on Drive with `get_last_checkpoint` resume. **Iterate-then-scale:** start ModernBERT-base, scale to ModernBERT-large for the final model.

**Bi-encoder (`bge-base-en-v1.5`):** `MultipleNegativesRankingLoss`, **large** batch (64+, in-batch negatives), `BatchSamplers.NO_DUPLICATES`, 2 epochs, lr 2e-5, hard-negative mining. Eval via `InformationRetrievalEvaluator` (`metric_for_best_model="eval_cosine_ndcg@10"`).

**Cross-encoder (`bge-reranker-v2-m3`):** `BinaryCrossEntropyLoss` (num_labels=1), 1 epoch, lr 2e-5; **hard-negative mining is the single biggest quality lever**. Eval via `CrossEncoderRerankingEvaluator`.

---

## 5. Evaluation

### 5.1 Metrics (what we report and why)

- **Classification:** **macro-F1 is the headline** (data is imbalanced — accuracy is misleading), plus per-class P/R, ROC-AUC, PR-AUC, confusion matrix, calibration. Reported as stratified 5-fold mean ± std.
- **Ranking:** **NDCG@10**, MAP, MRR, Precision@k, Recall@k. Bi-encoder retrieval Recall@100 and post-rerank NDCG@10 reported separately.
- **Skill extraction:** span-level BIO precision/recall/F1; ESCO-linking accuracy if linking enabled.
- **System:** p50/p95 latency vs targets (§7); throughput (resumes/s batched).

### 5.2 Projected results `[PROJECTED]`

The transformer must beat the TF-IDF floor by a meaningful margin to justify its cost; the table below states **targets**, to be replaced with measured 5-fold numbers post-training.

| Model | Task | Metric | Target `[PROJECTED]` |
|---|---|---|---|
| TF-IDF + LogReg (floor) | 24-class | macro-F1 | ~0.68–0.74 |
| ModernBERT-base | 24-class | macro-F1 | ~0.78–0.83 |
| **ModernBERT-large** | 24-class | macro-F1 | **~0.82–0.87** |
| ModernBERT (3-class head) | fit | macro-F1 | ~0.62–0.70 |
| `bge-base` retrieval | rank | Recall@100 | ~0.90+ |
| `bge-base` + `bge-reranker-v2-m3` | rank | NDCG@10 | ~0.75–0.85 |

> All figures `[PROJECTED]`. Final values are produced by the H100 run with fixed seeds and the 5-fold protocol; this card is updated in place once measured.

### 5.3 Error / slice analysis (planned)
Confusion-matrix inspection of top confused category pairs; **length-stratified** error (does accuracy drop above 512 tokens — the test of the long-context bet?); slices by category, length bucket, and fit label; SHAP for HR explainability; reranking-failure review feeding hard-negative mining.

---

## 6. Ethical Considerations, Caveats & Recommendations

**Hiring is a high-stakes, EU-AI-Act high-risk domain.** Mitigations baked into the system:

- **Human-in-the-loop, never auto-reject.** Every decision is a recommendation with cited evidence and a full trace; `REJECT` is surfaced, not executed.
- **Bias-blind scoring.** Strip name / gender / age / school before scoring; PII redaction (Presidio) before storage and before any LLM call. Offer a local-LLM (Ollama) path so resumes never leave the org.
- **Fairness auditing.** Adverse-impact ratio (selection-rate parity across protected groups) is a **gating** business metric; Fairlearn/AIF360 audits planned.
- **Skill matching is semantic + canonical (ESCO/SkillNER), not substring** — avoids the "ReactJS ≠ React" failure mode.
- **Data governance.** Consent + retention/auto-delete, encryption at rest, audit logs; never hard-code admin credentials.

**Caveats:**
- All performance numbers in §5 are `[PROJECTED]` until training completes.
- The fit dataset's **license is undeclared** — research-only; clear before redistribution/production.
- Trained/validated on **English** and the **24 categories** only; out-of-distribution inputs are unvalidated.
- The neural classifier may exceed the 350 ms CPU `/screen` target — mitigate with ONNX/int8, ModernBERT-base, or GPU serving (the TF-IDF floor always meets the target).
- `bge-base` is 512-ctx; for full-long-resume embedding, evaluate `BAAI/bge-m3` or `gte-large-en-v1.5` (8192 ctx) before adopting.

**Recommendations:** run the §6.3 rollout order (TF-IDF floor → ModernBERT-base + bge-base, measure lift → ModernBERT-large + reranker), keep humans in the loop, re-audit fairness on every model promotion, and treat thresholds as versioned, canary-tested config.

---

## 7. How to Load & Serve

**Serving.** Models are loaded **once at startup into singletons** (the single biggest latency lever) inside a FastAPI app, with a Gradio demo mounted on the same process/port (7860) on an HF Docker Space. Weights are baked into the image and pinned to a revision SHA. The default deployment runs **fully on CPU with the rule-based agent and zero paid API**; the Anthropic LLM brain and GPU classifier are opt-in.

**Endpoints:** `GET /health` · `POST /parse` · `POST /classify` · `POST /match` (batch rank) · `POST /screen` (full agentic pipeline) · `POST /batch` (async) · `GET /metrics`. Every response echoes `model_versions` and an `X-Request-ID`.

**Latency targets (CPU):** `/screen` end-to-end **~150–350 ms**; `/match` 100 resumes **~2–5 s** (batched `encode`).

**Minimal load example:**

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sentence_transformers import SentenceTransformer, CrossEncoder

# Classifier (fine-tuned ModernBERT, pinned to a revision SHA)
tok = AutoTokenizer.from_pretrained("models/classifier/1.0")
clf = AutoModelForSequenceClassification.from_pretrained("models/classifier/1.0")

# Ranker: retrieve then rerank
bi = SentenceTransformer("BAAI/bge-base-en-v1.5")          # MIT
ce = CrossEncoder("BAAI/bge-reranker-v2-m3")               # Apache-2.0

q = "Represent this sentence for searching relevant passages: " + jd_text
resume_emb = bi.encode(resume_texts, batch_size=64, normalize_embeddings=True)
# FAISS ANN top-K -> ce.predict([(jd_text, r) for r in topk]) -> sort -> top-10
```

```bash
# Health check returns loaded model_versions + revision SHAs
curl http://localhost:7860/health
```

---

### Model index (quick reference)

| Component | id | License |
|---|---|---|
| Classifier (primary) | `answerdotai/ModernBERT-large` | Apache-2.0 |
| Classifier (default) | `answerdotai/ModernBERT-base` | Apache-2.0 |
| Classifier (baseline) | `microsoft/deberta-v3-base` | MIT |
| Bi-encoder | `BAAI/bge-base-en-v1.5` | MIT |
| Cross-encoder | `BAAI/bge-reranker-v2-m3` | Apache-2.0 |
| Cross-encoder (light) | `cross-encoder/ms-marco-MiniLM-L6-v2` | Apache-2.0 |
| Skill extractor | `jjzha/jobbert_skill_extraction` | research |
| Knowledge extractor | `jjzha/jobbert_knowledge_extraction` | research |

**Bottom line:** every model is MIT/Apache-2.0 (no production license blocker); the only license caveat is the fit *dataset* (research-only). All performance numbers are `[PROJECTED]` until the H100 5-fold run lands.

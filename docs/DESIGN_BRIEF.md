All critical IDs verify exactly as the briefs claimed: dataset schemas, row counts, splits, licenses, model param counts, architectures, and licenses all match. I have everything needed. Here is the authoritative design brief.

---

# DESIGN BRIEF — Resume Screening & Ranking System (Project #2)

**Owner:** Lead Engineer · **Date:** 2026-06-26 · **Status:** Approved for implementation
**Deliverables:** (1) runnable Python repo, (2) H100 Colab training notebook, (3) full documentation.
**Verification note:** Every dataset id, schema, row count, split, license, model id, parameter count, and architecture asserted below was re-confirmed live on the Hugging Face Hub at brief-writing time. Anything unverified is explicitly flagged with a verified fallback.

---

## 0. System Overview

A **recruiter-facing** resume screening and ranking engine (distinct from the job-seeker-facing reference repo `Hunterdii/Smart-AI-Resume-Analyzer`, which is rule-based and scores one resume at a time). Our system **ranks N candidates against one JD** with trained ML, semantic retrieval+rerank, structured skill extraction, an agentic decision layer, a REST API + demo UI, and an H100 training pipeline.

Pipeline spine: **parse → classify → extract skills → rank vs JD → gap analysis → decision**, wrapped in a **deterministic state-machine agent** with an optional LLM brain and a full rule-based fallback (zero paid API required for a fully functional system).

Repo layout:
```
resume-screener/
├── src/resume_screener/
│   ├── parsing/        # PyMuPDF / pdfplumber / python-docx / OCR fallback
│   ├── models/         # classifier, bi-encoder, cross-encoder, skill extractor wrappers
│   ├── agent/          # AgentState, tools, orchestrators (rule + LLM), policy
│   ├── ranking/        # retrieve-then-rerank, FAISS index
│   ├── api/            # FastAPI app, schemas, batch worker
│   ├── ui/             # Gradio demo
│   └── privacy/        # Presidio redaction, bias-blind mode
├── scripts/            # download_data.py, prepare_splits.py, build_skill_gazetteer.py
├── notebooks/          # train_classifier_h100.ipynb, train_ranker_h100.ipynb
├── data/               # .gitignored — NEVER commit large data
├── models/             # registry: <name>/<version>/ (gitignored weights)
├── tests/
├── Dockerfile · requirements.txt · README.md · MODEL_CARD.md · DATA_CARD.md
```

---

## 1. DATA STACK (final, verified)

No large data is committed. Everything is pulled by `scripts/download_data.py` (HF `datasets` + optional `kagglehub`) into `data/` (gitignored). Splits are created reproducibly by `scripts/prepare_splits.py` (seed=42, stratified).

### 1.1 Resume → Job-Category Classification — `opensporks/resumes` ✅ VERIFIED
- **HF id:** `opensporks/resumes`
- **Rows:** 2,484 — single `train` split.
- **Schema (verified):** `ID` (int64), `Resume_str` (string, plain text — **the training input**), `Resume_html` (string), `Category` (string label).
- **Categories:** 24 (ACCOUNTANT, ADVOCATE, AGRICULTURE, APPAREL, ARTS, AUTOMOBILE, AVIATION, BANKING, BPO, BUSINESS-DEVELOPMENT, CHEF, CONSTRUCTION, CONSULTANT, DESIGNER, DIGITAL-MEDIA, ENGINEERING, FINANCE, FITNESS, HEALTHCARE, HR, INFORMATION-TECHNOLOGY, PUBLIC-RELATIONS, SALES, TEACHER).
- **License:** **CC0-1.0** (public domain — confirmed in metadata).
- **Splits we create:** stratified 80/10/10 train/val/test (seed=42). For the small size, also run stratified 5-fold CV for the headline metric.

### 1.2 Resume ↔ JD Fit / Matching — `cnamuangtoun/resume-job-description-fit` ✅ VERIFIED
- **HF id:** `cnamuangtoun/resume-job-description-fit`
- **Rows:** 8,725 total → `train` 6,241, `test` 1,884 (verified; **no validation split** — carve one from train, seed=42).
- **Schema (verified):** `resume_text` (string), `job_description_text` (string), `label` (string).
- **Labels:** 3-class — `No Fit`, `Potential Fit`, `Good Fit`. **Class-imbalanced** (`No Fit` ≈ 50% of train) → use class-weighted loss.
- **License:** ⚠️ **NOT declared** in metadata (no license tag, auto-generated card). **Acceptable for research/fine-tuning; flag before any redistribution or production deployment.** This is the only license caveat in the stack.
- **Use:** (a) train a 3-class **fit classifier**; (b) mine positive/hard-negative pairs for the bi-encoder; (c) build labeled pairs for the cross-encoder.

### 1.3 Skill Extraction — `jjzha/skillspan` ✅ VERIFIED (primary)
- **HF id:** `jjzha/skillspan`
- **Rows:** 11,542 → `train` 4,800, `validation` 3,174, `test` 3,569 (verified).
- **Schema (verified):** `idx` (int64), `tokens` (List[str]), `tags_skill` (List[str], BIO), `tags_knowledge` (List[str], BIO), `source` (string). **Drop-in for `AutoModelForTokenClassification`.**
- **License:** **CC-BY-4.0** (attribution).
- **Domain note:** annotated on job postings, not resumes — spans transfer well; cleanest BIO format available.

**Skill-extraction supporting sets (from research; treat secondary ones as load-and-verify-in-notebook):**
- `jjzha/green` — CC-BY-4.0, ~9,999 rows, same BIO format — augmentation (verified in Brief 1 as loadable; re-confirm in notebook).
- `Mehyaar/Annotated_NER_PDF_Resumes` — **MIT**, ~5,029 resume samples, char-span SKILL annotations. ⚠️ **Auto-viewer/parquet broken** — load from raw JSON and convert char-offsets → BIO yourself. Use only for resume-domain skill spans.
- `TechWolf/skill-extraction-tech` — CC-BY-4.0, ESCO v1.1.0 linking (eval-only, no train split). Use only if mapping spans → ESCO taxonomy.

> **For implementation we ship the skill extractor as a pretrained model (§2.4), not a from-scratch train.** `skillspan` is used only if we choose to fine-tune the token classifier; the gazetteer/ESCO layer needs no training.

### 1.4 Download mechanism (no committed data)
- `scripts/download_data.py` → `load_dataset("<id>")`, cache under `HF_HOME`; writes processed parquet/JSONL into `data/` (gitignored).
- Kaggle origin (optional, for raw PDFs): `snehaanbhawal/resume-dataset` via `kagglehub` — only if PDF parsing fixtures are needed.
- `data/.gitignore` = `*` (keep only a tiny `samples/` of ≤5 synthetic resumes for tests/CI).

### 1.5 DATA fallbacks
- If `opensporks/resumes` unavailable → **`Divyaamith/Kaggle-Resume`** (same 4-col schema, ~2,484 rows, license undeclared) → then **`brackozi/Resume`** (MIT, 962 rows, 2-col `Category`/`Resume`, smoke-test). **Avoid `Saba06huggingface/resume_dataset`** (malformed 3-row card dump).
- If `cnamuangtoun/...` unavailable → no equally-clean labeled HF alternative exists; fallback is to **derive weak-supervised fit labels** from category overlap + the cross-encoder, or use the Kaggle `pranavvenugo/resume-and-job-description` unlabeled pairs for retrieval-only training.
- If `jjzha/skillspan` unavailable → **`jjzha/green`** (same format) or skip neural extraction and rely on the gazetteer/ESCO layer.

---

## 2. MODEL STACK (final, verified)

**Training hardware:** Colab **H100 80GB**. **Serving default:** CPU-runnable (all picks are CPU-friendly at inference; reranker/classifier benefit from GPU but are bounded).

| Stage | Primary (verified id) | Light baseline | Mandatory floor |
|---|---|---|---|
| Resume classification (24 cls, long docs) | **`answerdotai/ModernBERT-large`** — 395.9M, Apache-2.0, **8192 ctx** ✅ | `answerdotai/ModernBERT-base` (149.7M) / `microsoft/deberta-v3-base` (~184M, MIT, 512 ctx) | **TF-IDF + LogisticRegression** (sklearn) |
| Fit classification (3 cls) | same encoder, 3-label head | DeBERTa-v3-base | TF-IDF + LinearSVC |
| Retrieval (bi-encoder) | **`BAAI/bge-base-en-v1.5`** — 109.5M, **MIT** ✅ | `sentence-transformers/all-mpnet-base-v2` (Apache-2.0) | cosine on TF-IDF |
| Rerank (cross-encoder) | **`BAAI/bge-reranker-v2-m3`** — 567.8M, **Apache-2.0**, xlm-roberta ✅ | `cross-encoder/ms-marco-MiniLM-L6-v2` (22.7M, Apache-2.0) | — |
| Skill extraction | **`jjzha/jobbert_skill_extraction`** — 107.7M, BERT, token-class ✅ + `jjzha/jobbert_knowledge_extraction` (108M) | `algiraldohe/lm-ner-linkedin-skills-recognition` (DistilBERT) | spaCy PhraseMatcher gazetteer |

All five primary ids verified live (param counts, architecture, license confirmed). Licenses are MIT/Apache-2.0 across the board — **no production license blockers** except dataset 1.2.

### 2.1 Long-resume handling (the decisive constraint)
- **ModernBERT path (primary):** `max_length=4096` (cap at the **95th-percentile** resume token length, not the global 8192, to save memory). Use **dynamic padding** (`DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8)`). On H100 80GB, ModernBERT-large @ 4096 + bf16 fits at a moderate batch; enable gradient checkpointing only if OOM.
- **DeBERTa/512 fallback path:** do **not** naive-truncate to first 512 (resumes back-load skills). Mitigations: (a) smart section extraction (keep Skills + Experience, drop boilerplate); (b) chunk into 512-token windows → classify → mean/max-pool logits; (c) hierarchical: encode chunks → small MLP over chunk embeddings.
- **Bi-encoder:** `bge-base-en-v1.5` is 512-ctx; for asymmetric JD→resume search apply BGE's query prefix `"Represent this sentence for searching relevant passages:"`. If full-long-resume embedding matters, step up to `Alibaba-NLP/gte-large-en-v1.5` or `BAAI/bge-m3` (both 8192 ctx) — verify in-notebook before adopting.

### 2.2 Skill normalization
Raw spans ("react", "ReactJS", "React.js") → canonicalize by linking to **ESCO/O*NET** via a spaCy + **SkillNER** gazetteer layer (rule-based, no GPU, auditable). Neural extractor gives recall on novel phrasing; gazetteer gives precision + canonical IDs for JD requirement matching. The gazetteer is built by `scripts/build_skill_gazetteer.py`.

---

## 3. END-TO-END PIPELINE + AGENT ARCHITECTURE

### 3.1 Pipeline (spine)
```
1. PARSE         file → clean text          ParserTool        (fail → CLARIFY, stop)
2. CLASSIFY      text → category + conf      ClassifierTool    (router signal)
3. ROUTE         (category,conf) → profile   Orchestrator      ← DECISION POINT 1
4. EXTRACT       text → resume_skills        SkillExtractorTool
   EXTRACT-JD    jd   → jd_skills (req/pref)  SkillExtractorTool
5. RANK/MATCH    resume×JD → score+evidence   MatcherTool       (retrieve→rerank)
6. GAP           jd_req vs resume → gaps      GapAnalysisTool
7. DECIDE        (score,conf,gaps) → action   DecisionPolicy    ← DECISION POINT 2
8. CLARIFY?      if CLARIFY → questions       brain|rules       ← DECISION POINT 3
9. RETURN        AgentState (action + score + rationale + gaps + Qs + trace)
```

For **ranking N candidates vs one JD**, step 5 is the two-stage **retrieve-then-rerank**: embed all resumes once (`bge-base`) → FAISS ANN top-K (≈100) → `bge-reranker-v2-m3` reranks top-K → top-10 to recruiter. Final fused score:
`score = 0.5·semantic + 0.4·skill_overlap + 0.1·experience` (route-tunable weights; the fusion weights are themselves validated, not hand-picked).

### 3.2 Agent: deterministic state machine + optional LLM brain
- **Single mutable `AgentState`** (dataclass/Pydantic) threaded through every step; serializable → returned as an audit trail in the API response.
- **5 tools**, uniform `run(**kwargs)->dict` contract, each declares `version`, never raises past the orchestrator (errors captured into `ToolTrace` with latency).
  - `ParserTool` (bytes→text), `ClassifierTool` (text→category+conf), `SkillExtractorTool` (text→skills+spans), `MatcherTool` (resume×JD→score+components+evidence), `GapAnalysisTool` (req vs present→gaps+severity).
- **Two interchangeable orchestrators** (`AGENT_BRAIN=rule|llm` via env), identical typed I/O:
  - **RuleOrchestrator** (default, no API): `rule_route`, `RulePolicy.decide`, `rule_questions` (templated).
  - **LLMOrchestrator** (optional, Anthropic SDK): same three methods (`route`/`decide`/`questions`) via prompts, returning the **same typed objects** — drop-in. Consult the **claude-api** skill for model ids/tool-use patterns when wiring.
- **Three decision points act on the model's own intermediate outputs** (the core agentic requirement): (1) routing by detected category+confidence selects matcher weighting profile + skills gazetteer; (2) policy branches on score/confidence/gap-severity; (3) clarifying questions generated on *uncertainty* (ambiguous category within δ, must-have possibly present under a synonym, unreadable section).

**Decision policy (deterministic; thresholds are versioned config):**
```
if not parsed_ok or text too short        -> CLARIFY (re-upload)
elif overall_confidence < CONF_LOW        -> CLARIFY (targeted questions)
elif score >= SHORTLIST_HI and no critical gaps -> SHORTLIST
elif score < REJECT_LO                     -> REJECT
else                                       -> REVIEW (human-in-the-loop)
```
**Human-in-the-loop framing:** the agent assists ranking, never auto-rejects irreversibly; every decision is evidence-cited and fully traced.

### 3.3 Parsing (upgrade over reference's PyPDF2)
Route: born-digital PDF → **PyMuPDF (fitz)** (fastest, strongest; note **AGPL-3.0** — fine for internal/OSS, needs commercial license for closed distribution) with **pdfplumber** (MIT-friendly) fallback for column/table-heavy; DOCX → **python-docx**; scanned/image-only pages → **Tesseract** OCR. Section segmentation = canonical-header detection + typography cues (PyMuPDF spans), optionally backed by a trained spaCy NER for non-standard headings. Contact via regex; **never** "name = first line".

---

## 4. DEPLOYMENT

### 4.1 FastAPI endpoints
- `GET /health` — liveness + readiness (models loaded?) + active `model_versions` + revision SHAs.
- `POST /parse` — `multipart` file → `{text, meta, latency_ms, version}`; `422 {detail, code:"PARSE_EMPTY"}` if unreadable.
- `POST /classify` — `{text}` → `{category, confidence, topk, latency_ms, version}`.
- `POST /match` — **batch rank** N resumes vs one JD: `{jd_text, resumes:[{id,text}], top_k}` → sorted `{ranking:[{id,score,rank,components,matched_skills,evidence}], jd_skills_required}`. JD embedded once; resumes in one batched `encode()`.
- `POST /screen` — **full agentic pipeline**, single resume: `multipart` file + `jd_text` → full `AgentState` (action, score, confidence, category, route, skills, gaps, rationale, clarifying_questions, trace, model_versions).
- `POST /batch` — async many resumes → `202 {job_id, status, count}`; `GET /batch/{job_id}` status; `GET /batch/{job_id}/result`.
- `GET /metrics` — Prometheus (latency/error/request counts).

Conventions: JSON in/out, `X-Request-ID` header, `model_versions` echoed in every response, errors as `{detail, code}`. **Models loaded once at startup into singletons** (the single biggest latency lever). Auth via API key/JWT + rate limiting.

### 4.2 Demo UI
**Gradio** (native on HF Spaces, port 7860), two tabs: *Single screen* (decision badge + score + rationale + gaps + clarifying Qs + trace) and *Batch rank vs JD* (`gr.Dataframe` of ranked candidates). `demo.queue(max_size=32)` for backpressure. UI calls FastAPI over HTTP or imports orchestrator in-process. (Streamlit acceptable as an alternative but Gradio is the default for Spaces.)

### 4.3 Batch
In-process `BackgroundTasks` for small/medium volumes; scale-out via Redis/RQ or Celery, idempotent per `resume_id`. **Throughput trick:** parse → collect texts → one batched `encoder.encode(texts, batch_size=64)` (10–50× vs per-resume on CPU).

### 4.4 Docker / HF Space
- Space SDK = **Docker**, port **7860**. Mount FastAPI under Gradio: `gr.mount_gradio_app(fastapi_app, demo, path="/")` so API + UI share one process/port.
- **Bake models into the image** (`python -c "...SentenceTransformer('BAAI/bge-base-en-v1.5')"` + classifier + spaCy) so cold start is offline-fast; persist `HF_HOME`.
- Pull HF weights pinned to a **revision SHA** (not `main`) for deterministic builds.
- Secrets (Anthropic key) only if `AGENT_BRAIN=llm`; default deployment needs none.

### 4.5 Versioning
Each tool exposes `version`; orchestrator records `model_versions` into every `AgentState` + response. Registry pins `name@semver` under `models/<name>/<version>/`; `MODEL_CONFIG` env selects active set (rollback = config change, not redeploy). **Thresholds are versioned config** (`policy@1.1`). Support shadow/canary by routing a % of traffic to `matcher@next` and comparing action distributions before promotion.

### 4.6 Latency targets (CPU)
| Stage | Target |
|---|---|
| Parse (PDF) | 20–60 ms |
| Classify (TF-IDF baseline) | 5–15 ms |
| Skill extract (spaCy) | 30–80 ms |
| SBERT encode (1 doc) | 30–120 ms |
| Match+gap+decide | <10 ms |
| **/screen end-to-end** | **~150–350 ms** |
| **/match, 100 resumes** | **~2–5 s** (batched encode) |

Levers: singletons, LRU cache on file-hash parses + text-hash embeddings, ONNX/int8 MiniLM, `run_in_threadpool` for CPU-bound calls, precomputed JD embeddings in FAISS. (Transformer classifier per-forward is heavier than the TF-IDF baseline; serve it on GPU or use ModernBERT-base / ONNX if the 350 ms target must hold under the neural classifier.)

---

## 5. TRAINING RECIPE (H100 Colab)

**Environment (do every session):** Colab ships CUDA-matched PyTorch 2.8/2.9 — **never `pip install torch`** (the #1 CUDA-mismatch cause). Pin only HF libs: `transformers>=4.46 datasets>=2.20 accelerate>=0.34 evaluate scikit-learn sentence-transformers>=5.0`. Redirect `HF_HOME` to Drive so cache + checkpoints survive disconnects. Assert `torch.cuda.is_bf16_supported()`.

### 5.1 Classifier (ModernBERT-large, 24-class; and 3-class fit head)
**Precision:** `bf16=True, tf32=True, fp16=False` (H100 Hopper; bf16 = no loss scaling, stable). Set `torch.backends.cuda.matmul.allow_tf32=True` + `cudnn.allow_tf32=True`. Attention: try `flash_attention_2` → fall back to `sdpa` → `eager`; `dtype=torch.bfloat16`. Don't compile flash-attn from source on Colab — use a prebuilt wheel or just use SDPA.

**Batch/accum:** effective batch **16–32** (`per_device_train_batch_size=16`, `gradient_accumulation_steps=1`). At ~2.5k rows, **big batches hurt generalization** — treat batch size as a regularizer, not a throughput knob. `gradient_checkpointing=False`, `torch_compile=False` (dataset too small to amortize compile warmup). `DataCollatorWithPadding(pad_to_multiple_of=8)`, `dataloader_num_workers=4`, persistent workers.

**Epochs / LR / scheduler:** `num_train_epochs=5` (early-stop will cut it), `learning_rate=2e-5`, linear scheduler with `warmup_ratio=0.1`.

**Regularization (combine mild ones — the dominant concern at this scale):** `weight_decay=0.01`, `label_smoothing_factor=0.1`, freeze embeddings + bottom 6 encoder layers (optionally add **layer-wise LR decay** ~0.9/layer), bump dropout to ~0.2 only if train≫val. **Class-weighted loss** (`compute_class_weight("balanced")` via a `compute_loss` subclass) — required for the imbalanced 3-class fit task and the long-tailed 24-class set. Report **macro-F1**, not accuracy.

**Early stopping / best model:** `eval_strategy="epoch"`, `save_strategy="epoch"` (must match), `save_total_limit=2`, `load_best_model_at_end=True`, `metric_for_best_model="f1"`, `greater_is_better=True`, `EarlyStoppingCallback(early_stopping_patience=3)`.

**Resume-from-checkpoint:** `output_dir` on Drive; `get_last_checkpoint(args.output_dir)` → `trainer.train(resume_from_checkpoint=last)` (restores model+optimizer+scheduler+RNG+global step). Re-run notebook top-to-bottom on reconnect.

**Reproducibility:** `seed=42, data_seed=42`; stratified 5-fold CV for the headline metric, report mean ± std. Note: deprecated `evaluation_strategy` is **removed in transformers 4.46** — use `eval_strategy`.

**Iterate-then-scale:** start `ModernBERT-base` to iterate fast → scale to `ModernBERT-large` for the final model. Keep DeBERTa-v3-base as a genuine contender (more sample-efficient on small/truncated data).

### 5.2 Ranking models (`sentence-transformers` v5 API)
**Bi-encoder (`bge-base-en-v1.5`):** `SentenceTransformerTrainer` + **`MultipleNegativesRankingLoss`** with **large** batch (64+; in-batch negatives → bigger is better, opposite of classification) + `BatchSamplers.NO_DUPLICATES`. `bf16=True, tf32=True`, `num_train_epochs=2`, `lr=2e-5`, `warmup_ratio=0.1`, `weight_decay=0.01`. Build pairs from dataset 1.2 (`Good Fit`/`Potential Fit` = positives) with **hard-negative mining**. Eval with **`InformationRetrievalEvaluator`** (NDCG@10, MRR, Recall@k); `metric_for_best_model="eval_cosine_ndcg@10"`. Use `CachedMultipleNegativesRankingLoss` if memory-tight.

**Cross-encoder (`bge-reranker-v2-m3`, or MiniLM for the light path):** `CrossEncoderTrainer` + **`BinaryCrossEntropyLoss`** (num_labels=1) on labeled `(resume, JD)` pairs (triplets → pos=1/neg=0). `bf16=True`, `num_train_epochs=1`, `lr=2e-5`, `warmup_ratio=0.1`. **Hard-negative mining (via `mine_hard_negatives` util) is the single biggest quality lever.** Eval with `CrossEncoderRerankingEvaluator`.

**Skill extractor:** ship pretrained `jjzha/jobbert_skill_extraction` + `jjzha/jobbert_knowledge_extraction` as-is; optionally fine-tune `AutoModelForTokenClassification` on `jjzha/skillspan` BIO tags using the same §5.1 regularization profile if domain F1 is insufficient.

---

## 6. SUCCESS METRICS + BASELINE/ERROR PLANS

### 6.1 Technical metrics
- **Classification (24-class & 3-class fit):** macro-F1 (headline), per-class precision/recall, ROC-AUC + PR-AUC, confusion matrix, calibration. Report stratified 5-fold mean ± std.
- **Ranking:** NDCG@10, MAP, MRR, Precision@k, Recall@k (bi-encoder retrieval recall@100 and post-rerank NDCG@10 separately).
- **Skill extraction:** span-level precision/recall/F1 (BIO), plus ESCO-linking accuracy on `TechWolf/skill-extraction-tech` if linking is enabled.
- **System:** p50/p95 latency per endpoint vs §4.6 targets; throughput (resumes/s batched).

### 6.2 Business metrics
- **Shortlist precision** (fraction of SHORTLIST that recruiters confirm as genuine interviews).
- **Time-to-shortlist** reduction vs manual.
- **REVIEW rate** (how often the agent defers to humans — should be bounded, not the dominant action).
- **Recruiter override rate** + feedback-loop label volume.
- **Adverse-impact ratio** (selection-rate parity across protected groups) — a *gating* business metric, not just technical.

### 6.3 Baseline comparison plan
Mandatory floor: **TF-IDF + LogisticRegression** (and LinearSVC), `class_weight="balanced"`, word+char n-grams, `sublinear_tf`. Report a **baseline-vs-tuned table** (macro-F1, P/R, AUC). The transformer must **beat the TF-IDF floor by a meaningful margin** to justify its cost. For ranking, baseline = cosine on TF-IDF / `all-mpnet-base-v2` with no reranker, vs fine-tuned `bge-base` + `bge-reranker-v2-m3`. Tuning via `RandomizedSearchCV`/Optuna; log everything (MLflow/W&B), fixed seeds.

**Rollout order:** (1) TF-IDF+LogReg + `all-mpnet-base-v2` + `ms-marco-MiniLM-L6-v2` reference system → (2) fine-tune `ModernBERT-base` + `bge-base`, measure lift → (3) scale to `ModernBERT-large` + `bge-reranker-v2-m3` + skill extraction.

### 6.4 Error analysis plan
- Confusion-matrix-driven inspection of top confused category pairs (e.g. Data Science vs Data Engineering analog).
- **Length-stratified** error: does accuracy drop on resumes > 512 tokens (validates the ModernBERT long-context bet)?
- Slice metrics by category, by resume length bucket, by `No Fit/Potential/Good`.
- **SHAP** on the classifier + surface top skills/sections driving each score (explainability for HR compliance).
- Ranking failure review: cases where the cross-encoder reorders the bi-encoder top-K wrongly → feeds hard-negative mining.
- Manual audit of every CLARIFY trigger to tune thresholds.

---

## 7. RISKS / PITFALLS / FALLBACKS

| Risk | Fallback / mitigation |
|---|---|
| **Dataset 1.2 has no declared license** | OK for research/fine-tune; **flag before redistribution/production**. Fallback: weak-supervised fit labels from category overlap, or retrieval-only training on unlabeled Kaggle pairs. |
| `opensporks/resumes` unavailable | `Divyaamith/Kaggle-Resume` → `brackozi/Resume` (MIT, smoke-test). Avoid `Saba06huggingface/resume_dataset` (malformed). |
| `Mehyaar/Annotated_NER_PDF_Resumes` viewer/parquet **broken** | Load raw JSON, convert char-offsets→BIO manually; or skip (it's secondary). |
| `jjzha/skillspan` unavailable | `jjzha/green` (same format), or rely on gazetteer/ESCO only. |
| **PyMuPDF AGPL-3.0** for closed-source distribution | Use **pdfplumber** (MIT-friendly) as the primary extractor in any closed-source build. |
| Long resumes blow 512-token cap | ModernBERT 4096 native; else chunk+pool / hierarchical (never naive-truncate). |
| `torch.compile` warmup dominates small runs | Keep `torch_compile=False`; SDPA gives most of the FA2 benefit free. |
| FA2 wheel mismatch on Colab | Use prebuilt wheel matching exact torch/CUDA/Python/ABI, or just use SDPA. |
| Overfitting on ~2.5k rows | Combined mild regularizers (§5.1), early stopping, 5-fold CV, freeze bottom layers, label smoothing, class weights. |
| Class imbalance (1.2 `No Fit` ≈50%) | Class-weighted loss; report macro-F1, never accuracy. |
| Colab disconnects mid-train | Checkpoints on Drive + `get_last_checkpoint` resume; `save_total_limit=2`. |
| Neural classifier breaks 350 ms latency on CPU | ONNX/int8, ModernBERT-base, or GPU serving; TF-IDF baseline always meets target. |
| **PII / fairness exposure** (EU AI Act = hiring is high-risk) | Presidio redaction pre-storage/pre-LLM; **bias-blind scoring** (strip name/gender/age/school); consent + retention/auto-delete; encryption at rest; audit logs; Fairlearn/AIF360 adverse-impact audit; human-in-the-loop, never auto-reject; never hard-code admin creds (the reference's mistake); offer local-LLM (Ollama) path so resumes never leave the org. |
| Skill synonym mismatch (ReactJS vs React) | Semantic matching + ESCO/SkillNER canonicalization, not substring matching (the reference's flaw). |

---

**Bottom line for implementers:** Build to the verified ids in §1–§2. The only license caveat is dataset 1.2 (`cnamuangtoun/resume-job-description-fit`, unspecified — research-only until cleared). Default deployment runs fully on CPU with the rule-based agent and zero paid API; the LLM brain and GPU classifier are opt-in upgrades. Ship the rollout in the §6.3 order so every neural component is justified against a measured baseline.
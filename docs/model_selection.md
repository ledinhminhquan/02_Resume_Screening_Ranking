# Model Selection & Optimization

**Project:** Resume Screening & Ranking System (Project #2)
**Author:** Le Dinh Minh Quan (23127460) · Package: `resume_screener`
**Status:** Approved for implementation · Date: 2026-06-26

This document covers assignment §5: the model architecture for every stage of the pipeline, why each model fits the business problem, the training procedure, the hyperparameter-tuning plan, the baseline-comparison plan with illustrative numbers, the error-analysis approach, and the engineering trade-offs we consciously accept.

---

## 1. Architecture Overview

The system is a five-stage pipeline — **parse → classify → extract skills → rank vs JD → gap analysis → decide**. Four learned components carry the modelling load. Each was selected against the decisive constraint of the domain: **resumes are long, the label distributions are imbalanced, and the system must run on CPU by default with zero paid API.**

| Stage | Selected model | Params | Architecture | License |
|---|---|---|---|---|
| Resume classification (24-class) | `answerdotai/ModernBERT-base` (default) → `ModernBERT-large` (final) | 149.7M → 395.9M | Encoder + linear classification head | Apache-2.0 |
| Fit classification (3-class) | Same encoder, 3-label head | — | Encoder + classification head | Apache-2.0 |
| Retrieval (bi-encoder) | `BAAI/bge-base-en-v1.5` | 109.5M | Siamese encoder → pooled embedding | MIT |
| Rerank (cross-encoder) | `BAAI/bge-reranker-v2-m3` | 567.8M | Joint cross-attention scorer | Apache-2.0 |
| Skill extraction | `jjzha/jobbert_skill_extraction` + `jjzha/jobbert_knowledge_extraction` | 107.7M + 108M | Token classification (BIO) | — |
| Classification floor | TF-IDF + LogisticRegression / LinearSVC | n/a | Sparse linear | BSD (sklearn) |

```
            ┌─────────────┐   ┌──────────────┐   ┌──────────────────┐
 resume ──▶ │ ModernBERT  │──▶│ JobBERT skill│──▶│ bge-base (FAISS) │──┐
   text     │  classifier │   │  extractor   │   │   retrieve top-K │  │
            └─────────────┘   └──────────────┘   └──────────────────┘  │
              category+conf      skills+spans          top-100          ▼
                                                              ┌──────────────────┐
   JD text ───────────────────────────────────────────────▶  │ bge-reranker-v2  │
                                                              │  rerank → top-10 │
                                                              └──────────────────┘
                                                                       │ fused score
                                                                       ▼  decision
```

The two-stage **retrieve-then-rerank** ranker is the heart of the matcher: the bi-encoder makes the *N candidates vs one JD* problem tractable (embed once, ANN search), and the cross-encoder buys back the precision the bi-encoder gives up.

---

## 2. Component Architectures & Business Justification

### 2.1 ModernBERT classification head
**Architecture.** A ModernBERT encoder with a mean/CLS-pooled representation feeding a single linear layer (`hidden → num_labels`), trained with cross-entropy. Two heads are instantiated from the same backbone family: a 24-way head for job-category routing and a 3-way head (`No Fit` / `Potential Fit` / `Good Fit`) for the fit task.

**Why it fits the business problem.** Resumes are long documents that **back-load skills** — the most discriminative content (skills, recent experience) sits late in the text. A 512-token encoder forced to truncate would systematically discard the evidence we most need. ModernBERT supports an **8192-token context** (we cap at `max_length=4096`, the 95th-percentile resume length, to bound memory). This makes the long-context bet directly testable in error analysis (§6). ModernBERT is also Apache-2.0 (no production blocker) and the base variant (149.7M) is CPU-servable.

**Why two sizes.** We iterate on `ModernBERT-base` for fast feedback, then scale to `ModernBERT-large` (395.9M) for the final headline number — the standard iterate-then-scale discipline.

### 2.2 Bi-encoder retriever (`bge-base-en-v1.5`)
**Architecture.** A siamese transformer that maps each resume and the JD into a shared embedding space; relevance is cosine similarity. Resumes are embedded **once** and indexed in **FAISS**; at query time the JD is embedded once and the index returns the top-K (≈100) nearest candidates.

**Why it fits.** Ranking *N candidates against one JD* is an O(N) similarity problem, not an O(N) cross-attention problem — pairwise cross-encoding all N resumes would be prohibitively slow. The bi-encoder makes the `/match 100 resumes ~2-5s` target achievable on CPU. It is asymmetric search, so we apply BGE's query prefix `"Represent this sentence for searching relevant passages:"`. License is MIT.

### 2.3 Cross-encoder reranker (`bge-reranker-v2-m3`)
**Architecture.** A single transformer that consumes the `(resume, JD)` pair **jointly** with full cross-attention and emits one relevance logit. Applied only to the bi-encoder's top-K, never to all N.

**Why it fits.** The bi-encoder trades precision for speed; the cross-encoder restores it on the short-list where it matters. This retrieve-then-rerank split is the canonical way to get both recall and precision within a latency budget. The light path (`cross-encoder/ms-marco-MiniLM-L6-v2`, 22.7M) exists for CPU-constrained deployments.

### 2.4 Token-classification skill extractor (`jjzha/jobbert_*`)
**Architecture.** `AutoModelForTokenClassification` over BIO tags — `tags_skill` and `tags_knowledge` — producing labelled spans. Shipped **pretrained** (no from-scratch training required); optionally fine-tuned on `jjzha/skillspan` (CC-BY-4.0, BIO format) if domain F1 is insufficient.

**Why it fits.** Gap analysis needs *structured* skills, not a bag of words. The neural extractor gives recall on novel phrasing; a spaCy + SkillNER gazetteer layer adds precision and **canonical ESCO/O*NET IDs** so "react", "ReactJS", and "React.js" all match a JD's "React" requirement. Neural for recall, gazetteer for precision and auditability.

### 2.5 TF-IDF + LogisticRegression baseline
**Architecture.** Word + char n-gram TF-IDF features (`sublinear_tf`) into LogisticRegression / LinearSVC with `class_weight="balanced"`.

**Why it exists.** It is the **mandatory floor**. A transformer that cannot beat a sparse linear model by a meaningful margin does not justify its cost, its latency, or its maintenance burden. The baseline also *always* meets the CPU latency target (`5-15 ms`), so it is the safety net if the neural classifier breaks the budget.

---

## 3. Training Procedure (H100 Colab)

### 3.1 Classifier (ModernBERT, 24-class and 3-class)

**Precision.** `bf16=True, tf32=True, fp16=False` on the H100 (Hopper). bf16 avoids loss scaling and is numerically stable; `torch.backends.cuda.matmul.allow_tf32=True` and `cudnn.allow_tf32=True` are enabled. Attention falls back `flash_attention_2 → sdpa → eager`.

**Batch size as a regularizer.** Effective batch **16–32** (`per_device_train_batch_size=16`, `gradient_accumulation_steps=1`). At ~2,484 rows, large batches *hurt* generalization, so batch size is treated as a regularizer, not a throughput knob. `gradient_checkpointing=False`, `torch_compile=False` (too small to amortize compile warmup). Dynamic padding via `DataCollatorWithPadding(pad_to_multiple_of=8)`.

**Optimization schedule.**

| Hyperparameter | Value |
|---|---|
| `learning_rate` | `2e-5` |
| scheduler | linear with `warmup_ratio=0.1` |
| `num_train_epochs` | 5 (early-stopped) |
| `weight_decay` | 0.01 |
| `label_smoothing_factor` | 0.1 |
| `seed` / `data_seed` | 42 / 42 |

**Regularization stack (the dominant concern at ~2.5k rows).** We combine *mild* regularizers rather than one aggressive one: weight decay 0.01, label smoothing 0.1, **freeze embeddings + bottom 6 encoder layers** (optionally layer-wise LR decay ~0.9/layer), and dropout bumped to ~0.2 only if train ≫ val. **Class-weighted loss** (`compute_class_weight("balanced")` via a `compute_loss` subclass) handles the long-tailed 24-class set and the imbalanced 3-class fit task (`No Fit` ≈ 50% of train).

**Early stopping & checkpointing.** `eval_strategy="epoch"`, `save_strategy="epoch"`, `save_total_limit=2`, `load_best_model_at_end=True`, `metric_for_best_model="f1"`, `greater_is_better=True`, `EarlyStoppingCallback(patience=3)`.

**Resume-from-checkpoint.** `output_dir` lives on Drive; `get_last_checkpoint(output_dir) → trainer.train(resume_from_checkpoint=last)` restores model + optimizer + scheduler + RNG + global step, surviving Colab disconnects.

**Reporting.** Headline metric is **macro-F1** (not accuracy — datasets are imbalanced), reported as **stratified 5-fold CV mean ± std**.

### 3.2 Ranking models (sentence-transformers v5)

- **Bi-encoder (`bge-base`):** `SentenceTransformerTrainer` + `MultipleNegativesRankingLoss`, **large batch (64+)** because in-batch negatives reward bigger batches (opposite of classification), `BatchSamplers.NO_DUPLICATES`, `num_train_epochs=2`, `lr=2e-5`, `warmup_ratio=0.1`, `weight_decay=0.01`, with **hard-negative mining** from dataset 1.2 positives. Eval via `InformationRetrievalEvaluator`, `metric_for_best_model="eval_cosine_ndcg@10"`.
- **Cross-encoder (`bge-reranker`):** `CrossEncoderTrainer` + `BinaryCrossEntropyLoss` (`num_labels=1`), `num_train_epochs=1`, `lr=2e-5`, `warmup_ratio=0.1`. **Hard-negative mining is the single biggest quality lever.** Eval via `CrossEncoderRerankingEvaluator`.
- **Skill extractor:** shipped pretrained; optional fine-tune on `skillspan` reuses the §3.1 regularization profile.

---

## 4. Hyperparameter-Tuning Plan

| Component | Search method | Key search space |
|---|---|---|
| TF-IDF + LogReg/SVC | `RandomizedSearchCV` (stratified k-fold) | n-gram range, `min_df`/`max_df`, `C`, word vs char, `sublinear_tf` |
| ModernBERT classifier | **Optuna** (TPE), pruned on val macro-F1 | `learning_rate` (1e-5–5e-5), `warmup_ratio`, `weight_decay`, `label_smoothing`, frozen-layer count, batch ∈ {16,24,32} |
| Bi-encoder | Optuna | batch size, epochs, hard-negative count/margin |
| Cross-encoder | Optuna | learning rate, hard-negative ratio |
| Score fusion | grid/Optuna on val NDCG | weights in `score = 0.5·semantic + 0.4·skill_overlap + 0.1·experience` |

Every trial logs to MLflow/W&B with fixed seeds. Budget is small (the dataset is small), so we prune aggressively and prefer few well-chosen dimensions over a wide sweep that overfits the validation split. **Fusion weights are validated, not hand-picked.**

---

## 5. Baseline Comparison Plan

**Rollout order** (each neural component must earn its place against a measured baseline):
1. Reference floor: TF-IDF + LogReg, `all-mpnet-base-v2` retriever, `ms-marco-MiniLM-L6-v2` reranker.
2. Fine-tune `ModernBERT-base` + `bge-base`; measure lift over (1).
3. Scale to `ModernBERT-large` + `bge-reranker-v2-m3` + skill extraction.

The transformer must **beat the TF-IDF floor by a meaningful margin** to justify its cost.

### 5.1 Illustrative results — *projected / expected ranges only*

> ⚠️ **The numbers below are illustrative targets, NOT measured results.** They communicate the *expected shape* of the comparison and the margin we consider "meaningful." Real figures come from stratified 5-fold CV at training time.

**Classification (24-class, macro-F1) — projected**

| Model | Macro-F1 (proj.) | p95 latency (CPU, proj.) | Notes |
|---|---|---|---|
| TF-IDF + LogisticRegression | ~0.62 | 5–15 ms | Mandatory floor |
| DeBERTa-v3-base (512, chunked) | ~0.73 | ~200 ms | Sample-efficient contender |
| ModernBERT-base | ~0.76 | ~250 ms | Iteration model |
| **ModernBERT-large (4096)** | **~0.78** | ~400 ms / GPU | Final headline |

**Ranking (resume↔JD) — projected**

| Configuration | NDCG@10 (proj.) | MRR (proj.) |
|---|---|---|
| TF-IDF cosine (no rerank) | ~0.55 | ~0.50 |
| `all-mpnet-base-v2` (no rerank) | ~0.68 | ~0.63 |
| `bge-base` + `bge-reranker-v2-m3` | ~0.80 | ~0.76 |

Headline classification metric is **macro-F1**; ranking metrics are **NDCG@10 / MAP / MRR**. Retrieval recall@100 (bi-encoder) and post-rerank NDCG@10 are reported separately so each stage's contribution is visible.

---

## 6. Error-Analysis Approach

- **Confusion pairs.** Inspect the top confused category pairs from the 24-class confusion matrix (e.g. the Data-Science-vs-Data-Engineering analog among the 24 labels). Drives label-definition and feature fixes.
- **Length-stratified error.** Bucket resumes by token length and check whether accuracy degrades above 512 tokens. This **directly validates (or refutes) the ModernBERT long-context bet** — the core architectural decision.
- **Slice metrics.** Per-category, per-length-bucket, and per-fit-class (`No Fit` / `Potential` / `Good`) breakdowns to surface where macro-F1 is being dragged down.
- **SHAP.** Run SHAP on the classifier and surface the top skills/sections driving each score — required explainability for HR compliance (hiring is EU AI Act high-risk).
- **Ranking failure review.** Cases where the cross-encoder reorders the bi-encoder top-K *wrongly* feed back into hard-negative mining.
- **CLARIFY audit.** Manually audit every CLARIFY trigger to tune decision thresholds.

---

## 7. Trade-offs

| Axis | Decision | Rationale |
|---|---|---|
| **Accuracy vs speed** | TF-IDF for the latency-critical path / `/screen` budget; neural for the headline number; GPU or ONNX/int8 when the neural classifier must hold the 350 ms CPU target | The baseline always meets `5-15 ms`; the transformer wins accuracy but costs latency. We keep both and serve by context. |
| **Recall vs precision (ranking)** | Bi-encoder for recall, cross-encoder rerank for precision | Single-stage cannot give both within budget; the two-stage split is the standard resolution. |
| **Complexity vs maintainability** | Pretrained skill extractor + rule-based gazetteer over a bespoke trained NER; rule-based agent default with optional LLM brain | Fewer trained components to maintain; the gazetteer is auditable and the rule path needs zero paid API. |
| **Model size vs deployability** | `ModernBERT-base` default, `-large` opt-in; light reranker path available | Default deployment stays CPU-runnable; quality upgrades are config switches, not redeploys. |
| **bf16/large-batch (ranking) vs small-batch (classification)** | Opposite batch regimes by task | Classification overfits on big batches at 2.5k rows; contrastive retrieval *benefits* from large in-batch negatives. |

**Bottom line.** Every neural component is justified against a measured floor in the §5 rollout order. The default configuration runs fully on CPU with the rule-based agent and zero paid API; `ModernBERT-large`, the cross-encoder reranker, and the LLM brain are opt-in upgrades whose lift is measured, not assumed.

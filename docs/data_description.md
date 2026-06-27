# Data Description Document

**Project:** Resume Screening & Ranking System (Project #2)
**Author:** Le Dinh Minh Quan (student id 23127460)
**Package:** `resume_screener`
**Date:** 2026-06-26
**Scope:** This document covers assignment §4 — data sources, licensing, sizes, language, preprocessing, splits, and known limitations/biases for every dataset the system trains or evaluates on. All ids, row counts, schemas, and licenses below were verified live on the Hugging Face Hub at design time.

---

## 1. Overview

The system uses **three task-specific datasets**, each pinned to a verified Hugging Face id. No large data is committed to the repository: everything is pulled on demand by `scripts/download_data.py` and materialised under `data/` (which is `.gitignore`d). All three datasets are **English**.

| # | Task | HF id | Rows | License | Role |
|---|------|-------|------|---------|------|
| 1 | Resume → job-category classification (24 classes) | `opensporks/resumes` | 2,484 | **CC0-1.0** (public domain) | Train + eval the document classifier |
| 2 | Resume ↔ JD fit / matching (3 classes) | `cnamuangtoun/resume-job-description-fit` | 8,725 (train 6,241 / test 1,884) | ⚠️ **NOT declared** — research-only | Fit classifier + bi/cross-encoder pair mining |
| 3 | Skill extraction (BIO token tagging) | `jjzha/skillspan` | 11,542 (4,800 / 3,174 / 3,569) | **CC-BY-4.0** (attribution) | Optional fine-tune of the token classifier |

> **Single licensing caveat — read this.** Dataset #2 (`cnamuangtoun/resume-job-description-fit`) carries **no license tag** in its Hub metadata (auto-generated card). It is acceptable for research and fine-tuning, but it **must be flagged before any redistribution or production deployment**. This is the only license blocker in the entire data/model stack; datasets #1 and #3 are cleanly licensed (CC0-1.0 and CC-BY-4.0 respectively).

---

## 2. Dataset details

### 2.1 `opensporks/resumes` — Resume Classification

- **HF id:** `opensporks/resumes`
- **Source:** Mirrors the well-known LiveCareer/Kaggle resume corpus (`snehaanbhawal/resume-dataset` lineage) — real-world resumes scraped and categorised by occupation.
- **Rows:** 2,484, single `train` split. Small — this drives the regularisation and 5-fold CV choices (§4).
- **Language:** English (US-centric, see §5).
- **License:** **CC0-1.0** — public domain, confirmed in metadata. No attribution or redistribution constraints.
- **Categories (24):** ACCOUNTANT, ADVOCATE, AGRICULTURE, APPAREL, ARTS, AUTOMOBILE, AVIATION, BANKING, BPO, BUSINESS-DEVELOPMENT, CHEF, CONSTRUCTION, CONSULTANT, DESIGNER, DIGITAL-MEDIA, ENGINEERING, FINANCE, FITNESS, HEALTHCARE, HR, INFORMATION-TECHNOLOGY, PUBLIC-RELATIONS, SALES, TEACHER.

**Schema**

| Column | Type | Description |
|--------|------|-------------|
| `ID` | int64 | Row identifier |
| `Resume_str` | string | Plain-text resume — **the training input** |
| `Resume_html` | string | HTML rendering (not used for training) |
| `Category` | string | Occupation label (one of 24) |

### 2.2 `cnamuangtoun/resume-job-description-fit` — Resume ↔ JD Matching

- **HF id:** `cnamuangtoun/resume-job-description-fit`
- **Source:** Paired resume/JD records labelled by recruiter-style fit judgement.
- **Rows:** 8,725 total → `train` 6,241, `test` 1,884. **No validation split exists** — we carve one from `train` (seed=42, stratified).
- **Language:** English.
- **License:** ⚠️ **NOT declared** (no license tag; auto-generated card). Research/fine-tuning only; flag before redistribution or production. See §1 caveat.
- **Labels (3-class):** `No Fit`, `Potential Fit`, `Good Fit`. **Class-imbalanced** — `No Fit` ≈ 50% of train → class-weighted loss, headline metric is macro-F1 (never accuracy).
- **Uses:** (a) train a 3-class fit classifier; (b) mine positive/hard-negative pairs for the `bge-base` bi-encoder; (c) build labelled `(resume, JD)` pairs for the `bge-reranker` cross-encoder.

**Schema**

| Column | Type | Description |
|--------|------|-------------|
| `resume_text` | string | Candidate resume text |
| `job_description_text` | string | Job description text |
| `label` | string | One of `No Fit` / `Potential Fit` / `Good Fit` |

### 2.3 `jjzha/skillspan` — Skill / Knowledge Extraction

- **HF id:** `jjzha/skillspan`
- **Source:** SkillSpan corpus — span-annotated skill/knowledge mentions over **job postings** (not resumes; see §5 transfer note).
- **Rows:** 11,542 → `train` 4,800, `validation` 3,174, `test` 3,569 (splits supplied by the dataset — used as-is).
- **Language:** English.
- **License:** **CC-BY-4.0** — attribution required (cite the SkillSpan authors in `DATA_CARD.md` and the report).
- **Format:** BIO token tagging, drop-in for `AutoModelForTokenClassification`. Cleanest BIO skill corpus available.

**Schema**

| Column | Type | Description |
|--------|------|-------------|
| `idx` | int64 | Sentence/row identifier |
| `tokens` | List[str] | Tokenised sentence |
| `tags_skill` | List[str] | BIO tags for **skill** spans |
| `tags_knowledge` | List[str] | BIO tags for **knowledge** spans |
| `source` | string | Provenance of the sentence |

> **Note:** The shipped system uses the pretrained `jjzha/jobbert_skill_extraction` + `jjzha/jobbert_knowledge_extraction` models for inference. `skillspan` is consumed **only if** we choose to fine-tune the token classifier; the gazetteer/ESCO canonicalisation layer needs no training data.

---

## 3. Preprocessing & cleaning

All steps are deterministic and implemented in `scripts/prepare_splits.py` and the parsing/privacy modules. The same text normalisation is applied at training time and at inference (`/parse`) so train/serve distributions match.

| Step | What it does | Why |
|------|--------------|-----|
| **PII anonymisation** | Microsoft **Presidio** redaction strips names, emails, phones, addresses before storage/LLM; **bias-blind mode** additionally removes gender/age/school signals. | EU AI Act classes hiring as high-risk; protects candidates and reduces classifier shortcutting on identity features. |
| **Whitespace normalisation** | Collapse runs of spaces/newlines/tabs to single separators; strip control chars; normalise unicode (NFKC). | Resumes from PDF/HTML extraction carry noisy whitespace. |
| **De-hyphenation** | Re-join words split across line breaks (`engi-\nneering` → `engineering`). | PDF column wrapping inserts spurious hyphens that fragment skill tokens. |
| **HTML stripping** | For dataset #1, train on `Resume_str`; `Resume_html` is ignored / tag-stripped if used. | Tags are not signal for category. |
| **Truncation** | Tokenise and cap at **`max_length=4096`** (the 95th-percentile resume length, not the global 8192) for ModernBERT; dynamic padding via `DataCollatorWithPadding(pad_to_multiple_of=8)`. DeBERTa/512 fallback uses smart-section extraction or chunk-and-pool — **never naive first-512 truncation** (resumes back-load skills). | Bounds memory while preserving the Skills/Experience sections that carry the label. |
| **Label normalisation** | Canonicalise category strings (consistent casing/hyphenation across 24 labels); map the 3 fit labels to a fixed ordinal index; for skills, validate BIO consistency (no `I-` without a preceding `B-`). | Prevents silent label-set drift and broken BIO sequences. |

---

## 4. Train / validation / test splits

| Dataset | Strategy | Rationale |
|---------|----------|-----------|
| `opensporks/resumes` (#1) | **Stratified 80/10/10** train/val/test, **seed=42**. Plus **stratified 5-fold CV** for the headline metric. | Single `train` split only → we must create our own. Stratification preserves the long-tailed 24-class distribution in every fold. At ~2.5k rows a single split is high-variance, so the **headline macro-F1 is reported as 5-fold mean ± std**, not a single number. |
| `cnamuangtoun/...` (#2) | Use the dataset's `test` (1,884) untouched as the held-out test set. **Carve a validation split from `train`** (stratified, seed=42), leaving the remainder for training. | Dataset ships no validation split; the official `test` must stay pristine for final reporting, so validation/early-stopping data comes from `train`. |
| `jjzha/skillspan` (#3) | Use the supplied `train` / `validation` / `test` splits **as-is**. | Splits are author-provided and standard for the benchmark; re-splitting would break comparability with published SkillSpan numbers. |

**Reproducibility:** `seed=42, data_seed=42` everywhere; stratification on the label column; split indices are regenerable from the script so no split files need committing.

---

## 5. Known limitations & potential biases

| Limitation / bias | Impact | Mitigation in this project |
|-------------------|--------|----------------------------|
| **US-centric LiveCareer resumes** (#1) | Vocabulary, formatting, schooling and job-title conventions skew to US English; non-US resumes may classify worse. | Documented in `DATA_CARD.md`; bias-blind mode strips school/locale signals; report slice metrics per category. |
| **24 coarse categories** (#1) | Occupations are broad (e.g. INFORMATION-TECHNOLOGY spans many roles); fine-grained role distinctions are lost. | Treat category as a routing signal, not a hiring decision; the matcher and skill gap analysis do the fine-grained work. |
| **Class imbalance** (#1 long-tailed, #2 `No Fit` ≈ 50%) | A naive model can win on accuracy by ignoring rare classes. | **Class-weighted loss**; headline metric is **macro-F1**, never accuracy; PR-AUC and per-class P/R reported. |
| **Small training set** (#1 ≈ 2,484 rows) | High overfitting risk for large transformers. | Combined mild regularisers (weight decay, label smoothing, frozen bottom layers), early stopping, **5-fold CV**, and a TF-IDF + LogisticRegression floor the transformer must beat. |
| **Undeclared license** (#2) | Cannot be redistributed or deployed to production as-is. | Research-only flag in every artefact; fallback is weak-supervised fit labels from category overlap, or retrieval-only training on unlabelled pairs. |
| **Skill spans trained on job postings, not resumes** (#3) | Domain shift — posting phrasing differs from resume phrasing. | Spans transfer reasonably; the rule-based ESCO/SkillNER gazetteer adds resume-side precision and canonical IDs; optional fine-tune on resume-domain spans if F1 is insufficient. |
| **Label noise / subjective fit** (#2) | "Potential vs Good Fit" boundaries are inherently fuzzy. | Human-in-the-loop decision policy (REVIEW action) never auto-rejects; every decision is evidence-cited and traced. |
| **PII & fairness exposure** | Hiring is EU AI Act high-risk; raw resumes contain protected attributes. | Presidio redaction, bias-blind scoring, adverse-impact (Fairlearn/AIF360) audit, audit logs, optional local-LLM path. |

---

## 6. Download & data-handling notes

- **No large data is committed.** `data/.gitignore` is `*`; only a tiny `samples/` of ≤5 synthetic resumes is kept for tests/CI.
- `scripts/download_data.py` runs `load_dataset("<id>")` for all three ids (HF `datasets`, cached under `HF_HOME`), then writes processed parquet/JSONL into `data/`.
- `scripts/prepare_splits.py` produces the stratified splits (seed=42) reproducibly — split indices are regenerated, not stored.
- Optional raw-PDF fixtures (`snehaanbhawal/resume-dataset`) are pulled via `kagglehub` only when PDF-parsing fixtures are needed.
- **Fallback chain** if a primary id is unavailable: #1 → `Divyaamith/Kaggle-Resume` → `brackozi/Resume` (MIT, smoke-test); #2 → weak-supervised fit labels (no equally-clean HF alternative); #3 → `jjzha/green` (same BIO format) or gazetteer-only extraction.

```
download_data.py ──> HF datasets cache (HF_HOME)
                       │
                       ├─ opensporks/resumes ─────────┐
                       ├─ cnamuangtoun/...fit ─────────┤──> prepare_splits.py (seed=42, stratified)
                       └─ jjzha/skillspan ─────────────┘        │
                                                                └─> data/ (gitignored) ─> train / val / test
```

---

**Bottom line.** Three English datasets, two cleanly licensed (CC0-1.0, CC-BY-4.0) and one (`cnamuangtoun/resume-job-description-fit`) with **no declared license — research-only until cleared**. Preprocessing centres on PII anonymisation, whitespace/de-hyphenation cleanup, length-aware truncation, and label normalisation. Splits are stratified 80/10/10 (seed=42) with 5-fold CV for the small classification set, a carved validation split for matching, and author splits for skills. The dominant risks are US-centric data, coarse categories, class imbalance, and posting-trained skill spans — each addressed by macro-F1 reporting, class weighting, regularisation, gazetteer canonicalisation, and a human-in-the-loop decision policy.

# Dataset Card (DATA_CARD)

**Project:** Resume Screening & Ranking System (Project #2)
**Author:** Le Dinh Minh Quan · **Student ID:** 23127460 · **Package:** `resume_screener`
**Date:** 2026-06-26 · **Status:** Approved for implementation

This card consolidates the three datasets that power the system into one authoritative reference: a resume → job-category **classification** set, a resume ↔ job-description **matching/fit** set, and a **skill-extraction** (BIO token-classification) set. It documents intended use, composition, collection, licensing, PII posture, recommended/discouraged uses, and the required attribution. All dataset IDs, schemas, row counts, splits, and licenses below were re-confirmed live on the Hugging Face Hub at brief-writing time.

---

## 1. Summary of Datasets

| # | Role | HF ID | Rows | License | Headline caveat |
|---|---|---|---|---|---|
| 1 | Resume → 24-class job category | `opensporks/resumes` | 2,484 | **CC0-1.0** (public domain) | Small + long-tailed → use macro-F1, stratified CV |
| 2 | Resume ↔ JD fit (3-class) | `cnamuangtoun/resume-job-description-fit` | 8,725 (train 6,241 / test 1,884) | **NOT declared** | Research/fine-tune only; **flag before redistribution/production** |
| 3 | Skill extraction (BIO NER) | `jjzha/skillspan` | 11,542 (4,800 / 3,174 / 3,569) | **CC-BY-4.0** | **Attribution required** (BibTeX in §8) |

No large data is committed to the repo. Everything is pulled by `scripts/download_data.py` (HF `datasets`, optional `kagglehub`) into `data/` (gitignored). Splits are created reproducibly by `scripts/prepare_splits.py` with `seed=42`, stratified.

---

## 2. Intended Use

These datasets jointly train and evaluate a **recruiter-facing** engine that ranks N candidates against one job description. Concretely:

- **Dataset 1** trains the resume **classifier** (24 job categories) that produces the routing signal at the first agent decision point (`category + confidence` → matcher weighting profile + skills gazetteer).
- **Dataset 2** trains the 3-class **fit classifier**, supplies positive/hard-negative pairs for the **bi-encoder** retriever (`BAAI/bge-base-en-v1.5`), and supplies labeled `(resume, JD)` pairs for the **cross-encoder** reranker (`BAAI/bge-reranker-v2-m3`).
- **Dataset 3** optionally fine-tunes the **skill extractor** (token classification, BIO `tags_skill` / `tags_knowledge`); the shipped default uses pretrained `jjzha/jobbert_skill_extraction` + `jjzha/jobbert_knowledge_extraction` as-is.

**Intended downstream task:** decision support (SHORTLIST / REVIEW / REJECT / CLARIFY) with a human always in the loop. The system **never auto-rejects irreversibly**; every decision is evidence-cited and fully traced.

**Out-of-scope by design:** automated, unsupervised hiring decisions; demographic profiling; any use where the model output is the final, unreviewed gate on a candidate.

---

## 3. Composition

### 3.1 `opensporks/resumes` — classification
- **Split:** single `train` split (2,484 rows). We carve **stratified 80/10/10** train/val/test (`seed=42`); for the small size we also run **stratified 5-fold CV** for the headline metric.
- **Schema (verified):** `ID` (int64), `Resume_str` (string, plain text — **the training input**), `Resume_html` (string), `Category` (string label).
- **24 categories:** ACCOUNTANT, ADVOCATE, AGRICULTURE, APPAREL, ARTS, AUTOMOBILE, AVIATION, BANKING, BPO, BUSINESS-DEVELOPMENT, CHEF, CONSTRUCTION, CONSULTANT, DESIGNER, DIGITAL-MEDIA, ENGINEERING, FINANCE, FITNESS, HEALTHCARE, HR, INFORMATION-TECHNOLOGY, PUBLIC-RELATIONS, SALES, TEACHER.
- **Distribution note:** long-tailed across categories; resumes are long documents (skills often back-loaded) → drives the ModernBERT long-context design (`max_length=4096`).

### 3.2 `cnamuangtoun/resume-job-description-fit` — matching/fit
- **Split:** `train` 6,241 / `test` 1,884 (no validation split → carve one from train, `seed=42`).
- **Schema (verified):** `resume_text` (string), `job_description_text` (string), `label` (string).
- **Labels:** 3-class — `No Fit`, `Potential Fit`, `Good Fit`. **Class-imbalanced** (`No Fit` ≈ 50% of train) → class-weighted loss; report **macro-F1**, never accuracy.

### 3.3 `jjzha/skillspan` — skill extraction
- **Split:** `train` 4,800 / `validation` 3,174 / `test` 3,569 (11,542 total).
- **Schema (verified):** `idx` (int64), `tokens` (List[str]), `tags_skill` (List[str], BIO), `tags_knowledge` (List[str], BIO), `source` (string). **Drop-in for `AutoModelForTokenClassification`.**
- **Domain note:** annotated on **job postings**, not resumes — spans transfer well, and it is the cleanest BIO format available.

### 3.4 Supporting / fallback sets (secondary)
| Set | License | Use |
|---|---|---|
| `jjzha/green` (~9,999 rows, same BIO) | CC-BY-4.0 | Augmentation / fallback for #3 |
| `Mehyaar/Annotated_NER_PDF_Resumes` (~5,029) | MIT | Resume-domain spans; **viewer/parquet broken → load raw JSON, char-offsets→BIO** |
| `TechWolf/skill-extraction-tech` (eval-only) | CC-BY-4.0 | ESCO v1.1.0 linking eval |
| `Divyaamith/Kaggle-Resume` (~2,484) → `brackozi/Resume` (962, MIT) | undeclared / MIT | Fallbacks for #1 (avoid `Saba06huggingface/resume_dataset`, malformed) |

---

## 4. Collection Process

- **Datasets 1 & fallbacks** originate from publicly scraped/aggregated resume corpora (Kaggle lineage: `snehaanbhawal/resume-dataset`), redistributed on the Hub. `Resume_str` is plain-text extracted; `Resume_html` preserves original markup.
- **Dataset 2** is an aggregated, auto-carded `(resume, JD, fit-label)` corpus; labels are categorical fit judgments. The dataset card is auto-generated, which is why **no license tag is present** (see §5).
- **Dataset 3 (`skillspan`)** is human-annotated on job-posting text with BIO skill/knowledge spans, released by the IT University of Copenhagen authors (Zhang et al., NAACL 2022); see §8.
- **Our processing:** `download_data.py` → `load_dataset("<id>")`, cache under `HF_HOME`, write processed parquet/JSONL into `data/` (gitignored). `prepare_splits.py` performs stratified, seeded splitting. No re-collection from primary sources is performed; we consume the Hub releases as-is.

---

## 5. Licensing

| Dataset | License | Redistribution posture |
|---|---|---|
| `opensporks/resumes` | **CC0-1.0** (public domain) | No restrictions; no attribution required (attribution still courteous). |
| `cnamuangtoun/resume-job-description-fit` | **NOT declared** (no license tag; auto-generated card) | **The single license caveat in the stack.** Acceptable for research / fine-tuning. **Flag and clear before any redistribution or production deployment.** Fallback if blocked: weak-supervised fit labels from category overlap + cross-encoder, or retrieval-only training on unlabeled Kaggle pairs. |
| `jjzha/skillspan` | **CC-BY-4.0** | Permitted with **attribution** — cite the paper (BibTeX in §8) and retain the license notice in any redistribution. |
| `jjzha/green` | CC-BY-4.0 | Attribution required (same family as `skillspan`). |
| `Mehyaar/Annotated_NER_PDF_Resumes` | MIT | Permissive; retain notice. |
| `TechWolf/skill-extraction-tech` | CC-BY-4.0 | Attribution required. |

**Net:** model weights and primary model licenses are MIT/Apache-2.0 across the board with no production blockers; the **only** dataset-level blocker is the undeclared license on Dataset 2.

---

## 6. PII Considerations

Resumes are inherently PII-dense — names, contact details, employers, schools, and inferable protected attributes (gender, age, ethnicity proxies). Hiring is classified **high-risk under the EU AI Act**, so PII and fairness handling are first-class, not afterthoughts.

- **Redaction:** Microsoft **Presidio** redaction is applied pre-storage and pre-LLM, so raw PII is not persisted or sent to any external brain by default.
- **Bias-blind scoring:** name, gender, age, and school signals are stripped before scoring to limit disparate impact; the rule-based agent runs with zero external API so resumes never leave the org by default. An optional local-LLM (Ollama) path is offered for the same reason.
- **Consent & retention:** consent gating, retention limits with auto-delete, encryption at rest, and audit logs are part of the deployment posture.
- **Fairness auditing:** adverse-impact / selection-rate parity is a **gating** business metric (Fairlearn / AIF360), not just a technical nicety.
- **Dataset-specific:** Datasets 1 and 2 may contain real or realistic resume text and therefore should be treated as PII-bearing even when public; Dataset 3 is job-posting text (low direct-PII risk). Only ≤5 **synthetic** sample resumes are committed to the repo for tests/CI — no real resumes are version-controlled.

---

## 7. Recommended and Discouraged Uses

**Recommended**
- Fine-tuning and evaluating resume classifiers, fit classifiers, retrievers, rerankers, and skill extractors for **recruiter decision support**.
- Benchmarking against the mandated TF-IDF + LogisticRegression / LinearSVC floor.
- Research, ablations, and reproducible offline evaluation with fixed seeds.

**Discouraged / Prohibited**
- **Redistributing Dataset 2** or deploying it to production before its license is cleared.
- Any **fully automated, unreviewed** accept/reject decision on a candidate.
- Demographic profiling, or scoring on protected attributes (the bias-blind mode exists precisely to prevent this).
- Treating model output as ground-truth fit; outputs are decision support requiring human-in-the-loop confirmation.
- Substring-only skill matching (e.g. "ReactJS" ≠ "React") — use the semantic + ESCO/SkillNER canonicalization layer.

---

## 8. Citation and Attribution

`jjzha/skillspan` is **CC-BY-4.0 and requires attribution.** Cite the SkillSpan paper in any derived work or redistribution:

```bibtex
@inproceedings{zhang-etal-2022-skillspan,
    title = "{S}kill{S}pan: Hard and Soft Skill Extraction from {E}nglish Job Postings",
    author = "Zhang, Mike and Jensen, Kristian and Sonniks, Sif and Plank, Barbara",
    booktitle = "Proceedings of the 2022 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies",
    month = jul,
    year = "2022",
    address = "Seattle, United States",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2022.naacl-main.366",
    doi = "10.18653/v1/2022.naacl-main.366",
    pages = "4962--4984"
}
```

**Other attributions**
- `opensporks/resumes` — CC0-1.0; no attribution required (lineage: Kaggle `snehaanbhawal/resume-dataset`).
- `cnamuangtoun/resume-job-description-fit` — no declared license; credit the Hub author `cnamuangtoun` and **clear licensing before redistribution**.
- `jjzha/green`, `TechWolf/skill-extraction-tech` — CC-BY-4.0; attribute the respective authors and retain license notices.
- `Mehyaar/Annotated_NER_PDF_Resumes` — MIT; retain the copyright/license notice.

---

## 9. Maintenance and Versioning

- Dataset IDs, schemas, and licenses are pinned and verified; any swap to a fallback (§3.4) is recorded in the model/data registry alongside the affected split.
- Splits are reproducible (`seed=42`, stratified); re-running `prepare_splits.py` regenerates identical partitions.
- This card is maintained alongside `MODEL_CARD.md`; changes to dataset choice or license status must update both.
- **Open caveat to watch:** the undeclared license on `cnamuangtoun/resume-job-description-fit` must be re-checked before any public release or production deployment.

# Problem Definition Document

**Project:** Resume Screening & Ranking System (Project #2)
**Author:** Le Dinh Minh Quan — Student ID 23127460
**Package:** `resume_screener`
**Date:** 2026-06-26 · **Status:** Approved scope

> This document covers Assignment §2 (Problem Definition). It establishes *why* the system exists, *who* it serves, *what* it must do, *why* NLP is the right tool, and *how* success is measured. All dataset, model, and metric references are consistent with the verified `DESIGN_BRIEF.md`.

---

## 1. Business Context & Motivation

Modern hiring funnels are bottlenecked at the **resume-screening** stage. A single open requisition for a popular role routinely attracts hundreds to thousands of applications, the large majority of which are screened **manually** by a recruiter reading free-form documents one at a time. This creates four compounding problems that the system targets directly:

| Pain point | Why it hurts | Consequence |
|---|---|---|
| **Volume / throughput** | Manual reading scales linearly with applicant count; recruiters are the bottleneck. | Slow time-to-shortlist, missed strong candidates buried deep in the stack. |
| **Cost & time** | Human screening time is the dominant cost in early-funnel hiring. | Expensive per-hire screening; opportunity cost of recruiter hours. |
| **Inconsistency** | Two recruiters (or the same recruiter at hour 1 vs hour 6) judge the same resume differently. | Non-reproducible decisions, fatigue-driven errors, poor auditability. |
| **Bias** | Unstructured human judgement is vulnerable to name/gender/age/school signals. | Legal and ethical exposure; hiring is classified **high-risk under the EU AI Act**. |

The motivation is therefore not merely to "go faster." It is to make early-funnel screening **faster, cheaper, more consistent, more auditable, and fairer simultaneously** — while keeping a human firmly in the loop. The system **assists** ranking; it never auto-rejects irreversibly, and every decision it produces is evidence-cited and fully traced.

This system is **recruiter-facing**: it ranks **N candidates against one job description (JD)**. That distinguishes it from job-seeker-facing tools (e.g. single-resume analyzers), which score one resume in isolation with brittle rule-based logic.

---

## 2. Target Users & Stakeholders

| Stakeholder | Primary need from the system | What "good" looks like for them |
|---|---|---|
| **Recruiters / Talent Sourcers** | Triage hundreds of resumes per JD quickly; a ranked shortlist with reasons. | A trustworthy top-10 list with score components, matched skills, and gaps; low manual-override rate. |
| **Hiring Managers** | Confidence that the shortlist reflects real fit, not keyword luck. | Evidence-cited rationale per candidate; explainable gap analysis. |
| **Candidates** | Fair, consistent evaluation regardless of resume formatting or identity. | Bias-blind scoring; no penalty for non-standard layout or synonyms. |
| **Compliance / Legal / HR Ops** | Defensible, auditable, non-discriminatory process. | Full decision trace, adverse-impact monitoring, PII controls, human-in-the-loop guarantee. |
| **ML / Platform Engineering** | Maintainable, versioned, observable service. | Singleton models, `model_versions` echoed per response, Prometheus metrics, config-driven thresholds. |

The **compliance** stakeholder is treated as a first-class user, not an afterthought: adverse-impact ratio is a *gating* business metric (§5.2), and PII redaction plus bias-blind scoring are part of the core design.

---

## 3. Precise Problem Statement

Given a **job description** and a set of **N candidate resumes** (PDF / DOCX / scanned image), the system must, for each resume:

1. **Parse** the raw file into clean, sectioned text (with OCR fallback for scanned pages).
2. **Classify** the resume into one of **24 job categories** (`opensporks/resumes`, CC0-1.0, 2,484 rows).
3. **Extract structured skills** (skill + knowledge spans) and normalize synonyms to canonical IDs.
4. **Rank / match** the resume against the JD via two-stage **retrieve-then-rerank**, producing a fused score with evidence:
   `score = 0.5·semantic + 0.4·skill_overlap + 0.1·experience` (route-tunable, validated weights).
5. **Analyze gaps** between JD-required skills and resume-present skills, with severity.
6. **Decide** an action: **SHORTLIST / REVIEW / REJECT / CLARIFY**, via a deterministic, versioned policy.

Formally, ranking is: produce an ordering of the N candidates by fit to one JD, surfacing the **top-10** to the recruiter. The matching signal is additionally grounded by a 3-class **fit classifier** (`No Fit` / `Potential Fit` / `Good Fit`, from `cnamuangtoun/resume-job-description-fit`, train 6,241 / test 1,884 — **license not declared, research-only, flag before redistribution**).

```mermaid
flowchart LR
  A[Resume file] --> P[PARSE]
  P --> C[CLASSIFY 24-cls]
  C --> R[ROUTE by category+conf]
  R --> S[EXTRACT skills]
  JD[Job description] --> SJ[EXTRACT JD skills]
  S --> M[RANK vs JD<br/>retrieve→rerank]
  SJ --> M
  M --> G[GAP analysis]
  G --> D[DECIDE<br/>SHORTLIST / REVIEW / REJECT / CLARIFY]
```

The pipeline is wrapped in a **deterministic state-machine agent** with an optional Anthropic LLM brain and a full rule-based fallback, so the default deployment runs on **CPU with zero paid API**. Three decision points act on the model's *own* intermediate outputs (routing on category+confidence, policy on score/confidence/gap-severity, clarifying questions on uncertainty) — this is the core agentic requirement.

---

## 4. Why NLP Is Required

Resume↔JD matching cannot be solved reliably with keyword/substring logic. The data is **long, unstructured natural-language text**, and the matching signal is **semantic**, not lexical:

- **Synonymy & surface variation.** "ReactJS", "React.js", and "React" are the same skill; "data scientist" and "ML engineer" overlap heavily. Substring matching misses all of these and produces false negatives. The system canonicalizes spans via an ESCO/SkillNER gazetteer layer plus a neural extractor (`jjzha/jobbert_skill_extraction` + `jjzha/jobbert_knowledge_extraction`).
- **Semantics over keywords.** A JD asking for "experience scaling distributed systems" should match a resume describing "built a horizontally-sharded service handling 1M req/s" even with **zero shared keywords**. This requires semantic embeddings (bi-encoder `BAAI/bge-base-en-v1.5`, MIT) and a cross-encoder reranker (`BAAI/bge-reranker-v2-m3`, Apache-2.0).
- **Long, unstructured documents.** Resumes are multi-page, back-load their most relevant content (skills/experience appear late), and have no fixed schema. Naive 512-token truncation discards the signal. The primary classifier `answerdotai/ModernBERT-base` (149.7M) / `ModernBERT-large` (395.9M, **8192-token context**) is chosen precisely to handle long documents natively; the fallback path chunks-and-pools rather than truncating.
- **Brittleness of rules.** Keyword filters are gameable (keyword-stuffing), formatting-sensitive, and fail silently on paraphrase. They cannot produce calibrated confidence, ranked ordering, or evidence — all of which the recruiter and compliance stakeholders require.

NLP is therefore not a convenience; it is the **enabling capability** without which the consistency, fairness, and ranking-quality goals are unreachable. A **TF-IDF + LogisticRegression** baseline is retained as a mandatory floor: the neural stack must beat it by a meaningful margin to justify its cost.

---

## 5. Success Metrics

Metrics are split into **business** outcomes (do recruiters and compliance benefit?) and **technical** outcomes (is the model itself good?). Both are required; a technically strong model that does not move business metrics — or that fails the fairness gate — is a failure.

### 5.1 Business Metrics

| Metric | Definition | Target / direction |
|---|---|---|
| **Time-to-shortlist reduction** | Wall-clock from JD posted to recruiter-ready shortlist, vs the manual baseline. | Large reduction (the headline ROI). |
| **Shortlist precision** | Fraction of SHORTLIST candidates recruiters confirm as genuine interviews. | High and trusted; the system's credibility metric. |
| **Recruiter override rate** | How often recruiters reverse the agent's action. | Low and bounded; tracked as feedback-loop label volume. |
| **REVIEW rate** | How often the agent defers to a human. | Bounded — REVIEW must not become the dominant action (else no automation benefit). |
| **Adverse-impact ratio** | Selection-rate parity across protected groups (4/5ths-style audit). | **Gating** metric: monitored with Fairlearn/AIF360; failure blocks rollout. |

### 5.2 Technical Metrics

| Component | Headline metric | Supporting metrics |
|---|---|---|
| **Classification** (24-cls & 3-cls fit) | **macro-F1** (NOT accuracy — datasets are imbalanced) | per-class P/R, ROC-AUC, PR-AUC, confusion matrix, calibration; stratified 5-fold mean ± std. |
| **Ranking** | **NDCG@10** | MAP, **MRR**, Precision@k, Recall@k (retrieval recall@100 and post-rerank NDCG@10 reported separately). |
| **Skill extraction** | span-level F1 (BIO) | span P/R; ESCO-linking accuracy if linking enabled. |
| **System / latency** | **p50 / p95 latency** per endpoint | `/screen` end-to-end ~150–350 ms (CPU); `/match` for 100 resumes ~2–5 s (batched encode); throughput (resumes/s). |

**Why macro-F1 is the headline.** The 24-class set is long-tailed and the 3-class fit set is imbalanced (`No Fit` ≈ 50% of train). Accuracy would reward majority-class prediction; macro-F1 forces balanced performance across all categories, including the rare ones a recruiter most needs surfaced.

---

## 6. Scope Boundaries (for clarity)

- **In scope:** recruiter-facing ranking of N resumes vs one JD; classification; skill extraction + gap analysis; deterministic agentic decisioning; REST API + Gradio demo; CPU-runnable default with optional LLM/GPU upgrades.
- **Out of scope (this project):** ATS integration, interview scheduling, offer management, and any **irreversible automated rejection** — the agent always defers final hiring authority to a human.

---

**Bottom line.** Recruiters are drowning in unstructured resumes, and manual screening is slow, costly, inconsistent, and bias-prone. This system reframes screening as a **rank-N-vs-JD** problem solved with semantic NLP, structured skill extraction, and an auditable agentic decision layer — measured against both **business** outcomes (time-to-shortlist, shortlist precision, override rate, adverse-impact) and **technical** outcomes (macro-F1, NDCG@10/MRR, p50/p95 latency), with fairness treated as a gating requirement, not a footnote.

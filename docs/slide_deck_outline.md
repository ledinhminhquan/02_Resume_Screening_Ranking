# Presentation Slide Deck Outline

**Project #2 — Resume Screening & Ranking System**
**Author:** Le Dinh Minh Quan (23127460) · **Package:** `resume_screener`
**Format:** 12 slides for the live assignment presentation, mapped 1:1 to the written report.
**Recommended pacing:** ~10–12 minutes of talking + 3 minutes Q&A. Aim for ~45–75 seconds per content slide; do not read bullets verbatim. Each slide below lists a **title**, **3–5 talking bullets**, and a **visual note** for the figure/diagram to place on that slide.

> Design convention: keep a persistent footer (`Resume Screening & Ranking · Quan 23127460 · slide N/12`), one dominant visual per slide, and a single accent color for decision badges (SHORTLIST = green, REVIEW = amber, REJECT = red, CLARIFY = blue). Charts must show numbers, not adjectives.

---

## Slide 1 — Title & Project Info

- **Title:** *Resume Screening & Ranking System* — a recruiter-facing NLP engine that ranks N candidates against one job description.
- Author: Le Dinh Minh Quan (23127460); course: NLP in Industry — Final Assignment, Project #2; date 2026-06-26.
- One-line value proposition: "Parse → classify → extract skills → rank → decide", with an agentic decision layer and a full rule-based fallback that runs on CPU with **zero paid API**.
- Scope tag: solo project with simulated team roles (Lead Engineer / Data / MLOps / Ethics hats).

> **Visual:** Clean title card. Center the pipeline spine as a thin horizontal chip strip (`PARSE · CLASSIFY · EXTRACT · RANK · DECIDE`) under the title. Optional small HF-Spaces/Docker logos to signal "deployed, not just a notebook."

---

## Slide 2 — Business Problem & Motivation

- **Pain:** recruiters manually screen hundreds of resumes per req; slow, inconsistent, and the bottleneck is *ranking against one JD*, not scoring a single resume.
- **Gap vs. reference tools:** the popular `Hunterdii/Smart-AI-Resume-Analyzer` is rule-based, job-seeker-facing, and scores one resume at a time. We are recruiter-facing and rank **N candidates vs one JD** with trained ML + semantic rerank.
- **Why it is hard:** long documents (resumes back-load skills past 512 tokens), skill-synonym mismatch (React vs ReactJS), and class imbalance across 24 job categories.
- **Stakes:** hiring is **high-risk under the EU AI Act** — accuracy alone is not enough; fairness, PII handling, and human-in-the-loop are first-class requirements.

> **Visual:** Before/After split. Left = a recruiter buried under a stack of resumes (manual, hours). Right = a ranked shortlist table with decision badges (automated, seconds). Add a callout box: "Target: /screen ~150–350 ms CPU; /match 100 resumes ~2–5 s."

---

## Slide 3 — Proposed NLP Solution

- **Five-stage spine:** parse the file → classify into 1 of 24 job categories → extract skills → rank the resume vs the JD → gap analysis → decision (SHORTLIST / REVIEW / REJECT / CLARIFY).
- **Trained ML, not rules:** transformer classifier (macro-F1 headline) + two-stage retrieve-then-rerank for matching + neural skill extractor with a gazetteer/ESCO normalization layer.
- **Agentic wrapper:** a deterministic state machine acts on the model's own intermediate outputs at three decision points (route, decide, clarify), with an optional Anthropic LLM brain and a full rule-based fallback.
- **Headline metric is macro-F1** (datasets are imbalanced — accuracy would be misleading); ranking judged by NDCG@10 / MAP / MRR.

> **Visual:** Left-to-right flow of the five stages as labeled boxes, each annotated with the tool that runs it (`ParserTool`, `ClassifierTool`, `SkillExtractorTool`, `MatcherTool`, `GapAnalysisTool`, `DecisionPolicy`). Mark the three decision points with a diamond icon.

---

## Slide 4 — System Architecture Diagram

- **Single mutable `AgentState`** (Pydantic) is threaded through every tool and returned as a serializable **audit trail** in the API response.
- **Two interchangeable orchestrators** with identical typed I/O: `RuleOrchestrator` (default, no API) and `LLMOrchestrator` (Anthropic SDK), selected by `AGENT_BRAIN=rule|llm`.
- **Matching is two-stage:** embed all resumes once with `bge-base` → FAISS ANN top-K (~100) → `bge-reranker-v2-m3` reranks → top-10 to recruiter. Fused score `0.5·semantic + 0.4·skill_overlap + 0.1·experience` (weights validated, not hand-picked).
- Serving: models loaded once into **singletons** at startup; every response echoes `model_versions` + revision SHAs.

> **Visual:** The central mermaid/ASCII architecture diagram (largest figure in the deck).
>
> ```
>  file ─▶ ParserTool ─▶ ClassifierTool ─▶ [ROUTE]
>                                            │
>          SkillExtractorTool (resume + JD) ◀┘
>                    │
>          MatcherTool  ──▶ retrieve (bge-base + FAISS) ──▶ rerank (bge-reranker-v2-m3)
>                    │
>          GapAnalysisTool ─▶ [DECIDE] ─▶ SHORTLIST / REVIEW / REJECT / CLARIFY
>                                            │
>                              AgentState (action + score + gaps + trace)
> ```
> Overlay the rule|llm brain swap as a side toggle.

---

## Slide 5 — Data Overview

- **Three pinned, license-checked datasets**, none committed to the repo (pulled by `download_data.py`, split reproducibly at seed=42).
- Classification + matching + skills cover the full pipeline; the one license caveat (dataset 1.2) is flagged explicitly as research-only.
- Splitting strategy: stratified 80/10/10 + 5-fold CV for the small classification set; carve a validation split from the matching train set (no native val split).

| Dataset | HF id | Size | Use | License |
|---|---|---|---|---|
| Resume → category | `opensporks/resumes` | 2,484 rows, 24 categories | 24-class classification | **CC0-1.0** |
| Resume ↔ JD fit | `cnamuangtoun/resume-job-description-fit` | train 6,241 / test 1,884 | 3-class fit + pair mining | ⚠️ **undeclared → research-only** |
| Skill spans | `jjzha/skillspan` | train 4,800 / val 3,174 / test 3,569 | BIO skill/knowledge tags | **CC-BY-4.0** |

> **Visual:** The three-row table above, plus a small bar chart of the 24-category class distribution (long-tailed) to visually justify "macro-F1, not accuracy." Put a red flag icon next to dataset 1.2's license cell.

---

## Slide 6 — Model & Evaluation Results

- **Model stack:** classifier `answerdotai/ModernBERT-base` (149.7M, default) → `ModernBERT-large` (395.9M, 8192 ctx) primary; baselines `microsoft/deberta-v3-base` and **TF-IDF + LogisticRegression** (mandatory floor).
- **Ranker:** bi-encoder `BAAI/bge-base-en-v1.5` (MIT) + cross-encoder `BAAI/bge-reranker-v2-m3` (Apache-2.0); light path `cross-encoder/ms-marco-MiniLM-L6-v2`.
- **Training (H100 Colab):** bf16+tf32, effective batch 16–32, lr 2e-5, 5 epochs + early stopping (patience 3), class-weighted loss, label smoothing 0.1, freeze bottom layers — tuned against overfitting on ~2.5k rows.
- **Evaluation discipline:** report baseline-vs-tuned macro-F1 (mean ± std over 5 folds); the transformer must beat the TF-IDF floor by a meaningful margin to justify its cost.

> **Visual:** Two side-by-side panels. (1) Baseline-vs-tuned macro-F1 bar chart (TF-IDF → ModernBERT-base → ModernBERT-large). (2) Ranking metrics table (retrieval Recall@100, post-rerank NDCG@10 / MAP / MRR). Reserve a confusion-matrix thumbnail in the corner for the error-analysis callout.

---

## Slide 7 — Agentic AI Component

- **Three decision points** act on the model's own intermediate outputs (the core agentic requirement): (1) **route** by detected category + confidence → picks matcher weighting profile + gazetteer; (2) **decide** by score / confidence / gap severity; (3) **clarify** generated on uncertainty.
- **Deterministic decision policy** (versioned thresholds): not-parsed or low-confidence → CLARIFY; high score + no critical gaps → SHORTLIST; very low score → REJECT; otherwise → REVIEW.
- **Five tools** share a uniform `run(**kwargs)->dict` contract, each declares a `version`, and none raises past the orchestrator (errors captured into `ToolTrace` with latency).
- **Human-in-the-loop by design:** the agent assists ranking, never auto-rejects irreversibly; every decision is evidence-cited and fully traced.

> **Visual:** State-machine diagram with the three decision diamonds and the four terminal badges (SHORTLIST/REVIEW/REJECT/CLARIFY). Show the `rule | llm` brain as a pluggable box feeding `route/decide/questions`. Inset the decision-policy pseudocode block.

---

## Slide 8 — Deployment Overview

- **FastAPI** with 7 endpoints: `/health`, `/parse`, `/classify`, `/match` (batch rank N vs JD), `/screen` (full agentic pipeline), `/batch` (async), `/metrics` (Prometheus).
- **Gradio demo** (two tabs: single-screen with decision badge + trace, and batch-rank-vs-JD dataframe), mounted with FastAPI in one process via `gr.mount_gradio_app`.
- **Docker on HF Spaces**, port 7860; models baked into the image + pinned to revision SHAs for deterministic, offline-fast cold start; default deployment needs **no secrets** (LLM brain opt-in).
- **Latency targets (CPU):** `/screen` ~150–350 ms end-to-end; `/match` 100 resumes ~2–5 s via one batched `encode()`. Levers: singletons, LRU caches, precomputed JD embeddings in FAISS.

> **Visual:** Deployment topology — Client → HF Space (Docker, :7860) → [Gradio UI + FastAPI] → model singletons (classifier / bge-base+FAISS / bge-reranker / skill extractor). Annotate the two headline latency numbers as badges on the relevant endpoints.

---

## Slide 9 — Ethics, Privacy & Risks

- **Hiring = high-risk under the EU AI Act**; we treat fairness as a *gating* business metric (adverse-impact / selection-rate parity), not an afterthought.
- **Privacy:** Presidio PII redaction before storage/LLM; **bias-blind scoring** strips name/gender/age/school; consent + retention/auto-delete; encryption at rest; audit logs; optional local-LLM (Ollama) path so resumes never leave the org.
- **Top technical risks & mitigations:** dataset 1.2 undeclared license → research-only until cleared; long resumes blow the 512-token cap → ModernBERT 4096 native (never naive-truncate); skill-synonym mismatch → ESCO/SkillNER canonicalization, not substring matching.
- **Guardrail:** human-in-the-loop, never hard-code admin creds (the reference tool's mistake), every decision evidence-cited and reversible.

> **Visual:** Two-column risk table (Risk → Mitigation) using the §7 brief rows, with a privacy-flow strip on top: `raw resume → Presidio redact → bias-blind strip → score`. Put the EU-AI-Act "high-risk" stamp prominently.

---

## Slide 10 — Continual Learning & Monitoring

- **Feedback loop:** recruiter overrides and confirmed-interview outcomes become labels; track recruiter override rate + REVIEW rate (REVIEW must be bounded, not the dominant action).
- **Monitoring:** `/metrics` exposes p50/p95 latency, error and request counts (Prometheus); slice metrics by category, by resume-length bucket, and by fit class to catch drift early.
- **Safe rollout:** thresholds are versioned config (`policy@1.1`); shadow/canary route a % of traffic to `matcher@next` and compare **action distributions** before promotion — rollback is a config change, not a redeploy.
- **Error-analysis cadence:** confusion-matrix-driven inspection of confused category pairs, length-stratified error (validates the long-context bet), SHAP for explainability, manual audit of every CLARIFY trigger.

> **Visual:** Closed-loop diagram: `Serve → Monitor (/metrics + slices) → Recruiter feedback → Retrain/Re-threshold → Shadow/Canary → Promote` arrows back to Serve. Add a small p50/p95 latency dashboard mockup and a business-metrics chip row (shortlist precision, override rate, adverse-impact ratio).

---

## Slide 11 — Key Takeaways & Future Work

- **Takeaway 1:** a recruiter-facing system that *ranks* (not just scores), with trained ML beating a TF-IDF floor and a two-stage retrieve-then-rerank matcher.
- **Takeaway 2:** genuinely **agentic** — three decision points on the model's own outputs, deterministic + auditable, with a zero-paid-API CPU default and an opt-in LLM brain.
- **Takeaway 3:** **ethics built in, not bolted on** — bias-blind scoring, PII redaction, human-in-the-loop, adverse-impact auditing for a high-risk domain.
- **Future work:** long-context bi-encoder (`bge-m3` / `gte-large` 8192 ctx) for full-resume embedding; ONNX/int8 to hold the latency target under the neural classifier on CPU; ESCO span-linking; clear/replace dataset 1.2 before any production redistribution.

> **Visual:** Three "what we built" pillars on the left (Ranks / Agentic / Ethical) and a short prioritized future-work roadmap list on the right. Keep it skimmable — this is the slide judges screenshot.

---

## Slide 12 — Q&A

- Thank-you + contact line: Le Dinh Minh Quan (23127460), `resume_screener`.
- Repo / demo pointer: HF Space (Docker, port 7860) + FastAPI `/health`, `/screen`, `/match`.
- One-line recap to anchor questions: "Parse → classify → extract → rank → decide, agentic and CPU-runnable, macro-F1 headline."
- Anticipated-question backup pointers (kept as hidden/appendix slides): full hyperparameter table, confusion matrix, latency breakdown table, dataset license details.

> **Visual:** Minimal "Questions?" card reusing the title-card pipeline strip. Keep the deck's strongest single figure (the architecture diagram from slide 4) as a faint background watermark so the audience has an anchor while asking questions. Append hidden backup slides after this one.

---

### Slide-to-Report Mapping (quick reference)

| Slide | Report section |
|---|---|
| 1 Title | Cover / metadata |
| 2 Business Problem | §0 System Overview / motivation |
| 3 NLP Solution | §0 + §3 pipeline spine |
| 4 Architecture | §3 pipeline + agent architecture |
| 5 Data Overview | §1 Data Stack |
| 6 Model & Results | §2 Model Stack + §5 Training + §6 Metrics |
| 7 Agentic Component | §3.2 agent / decision policy |
| 8 Deployment | §4 Deployment |
| 9 Ethics/Privacy/Risks | §7 Risks + privacy module |
| 10 Continual Learning | §4.5 versioning + §6 monitoring/error analysis |
| 11 Takeaways & Future Work | §2.1 / §6.3 rollout / conclusions |
| 12 Q&A | — |

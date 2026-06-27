# Ethics & Responsible AI

**Project:** Resume Screening & Ranking System (Project #2)
**Author:** Le Dinh Minh Quan (23127460) · Package: `resume_screener`
**Date:** 2026-06-26 · **Status:** Aligned to assignment §11

> **Regulatory framing.** Automated hiring is classified as a **high-risk** application under the **EU AI Act**, and is subject to anti-discrimination law (e.g. EEOC guidance, NYC Local Law 144 bias-audit requirements). This system is therefore designed from the ground up as a **decision-support** tool that ranks and explains, **never an autonomous gatekeeper**. The agent's decision policy makes this structural: there is no irreversible auto-reject path that bypasses a human.

---

## 1. Who benefits, who could be harmed

Ethical analysis starts by naming the stakeholders on both sides of the system, because the same mechanism (ranking N candidates against one job description) helps some people precisely by deprioritizing others.

| Stakeholder | How they benefit | How they could be harmed |
|---|---|---|
| **Recruiters / hiring teams** | Faster triage of large applicant pools; evidence-cited rationale reduces manual reading; consistent, logged criteria | Automation bias — over-trusting a SHORTLIST/REJECT signal; legal exposure if the tool encodes discrimination |
| **Qualified candidates** | Surfaced on merit even when buried in a large pool; skills matched semantically (ReactJS ≈ React) rather than by keyword luck | Strong candidates with non-standard resume formatting or career gaps mis-scored by parsing or length artifacts |
| **Candidates filtered out** | Faster, more consistent rejection feedback than silent black-hole pipelines | **Primary harm group** — rejected via biased proxies (name, gender, school) or a parsing failure they never see |
| **Demographic / protected groups** | Bias-blind scoring removes some signals manual reviewers act on unconsciously | **Disparate impact** — if training data encodes historical bias, the model can systematically under-rank a group at scale and at speed |
| **The organization** | Audit trail, reproducibility, defensible criteria | Reputational and regulatory damage if fairness is not measured and the system is misused |

The asymmetry is the core ethical fact: a recruiter benefits from one correct SHORTLIST, but a filtered-out candidate bears the full cost of one wrong REJECT — and a biased model produces that wrong answer **systematically and at scale**, not randomly. The whole responsible-AI design exists to protect the bottom three rows of this table.

---

## 2. Bias & fairness risks

### 2.1 Sources of bias

- **Proxy variables for protected attributes.** Names, gendered terms, photos, graduation years (a proxy for age), school and zip-code signals all correlate with race, gender, age, and class. A model that reads raw resume text can learn these correlations even when no protected attribute is explicit.
- **Training-data bias.** The classification set (`opensporks/resumes`, 2,484 rows, 24 categories) and the matching set (`cnamuangtoun/resume-job-description-fit`, train 6,241 / test 1,884, labels *No Fit / Potential Fit / Good Fit*) reflect whatever historical labeling produced them. The matching set is **class-imbalanced** (`No Fit` ≈ 50% of train); a model that optimizes accuracy would simply learn to reject. The matching dataset additionally has **no declared license** — it is treated as research-only and flagged before any redistribution or production use.
- **Automation bias.** Once a tool prints "REJECT," a busy recruiter is psychologically primed to agree. The harm is not only the model error but the human deference it induces.
- **Length / format artifacts.** Resumes back-load skills; naive 512-token truncation would silently penalize longer or differently-structured resumes — a bias correlated with seniority and verbosity norms that themselves vary across groups.

### 2.2 Mitigations built into the system

| Risk | Concrete mitigation in this system |
|---|---|
| Name / gender / age / school proxies | **Bias-blind mode** (`src/resume_screener/privacy/`) — Presidio-based redaction strips name, gender, age, and school signals **before** scoring or any LLM call |
| Training-data imbalance | **Class-weighted loss** + **macro-F1 as the headline metric** (never accuracy), so minority classes cannot be ignored; stratified 5-fold CV with mean ± std |
| Automation bias | Decision policy emits **REVIEW** (human-in-the-loop) for the ambiguous middle band; **never an irreversible auto-reject**; every output is evidence-cited so the recruiter must engage with reasons, not a verdict |
| Disparate impact | **Adverse-impact ratio** (selection-rate parity across protected groups) is a **gating** business metric; Fairlearn / AIF360 audits planned in the evaluation harness |
| Length / truncation bias | ModernBERT native long context (4096, up to 8192) + length-stratified error analysis to prove accuracy does **not** collapse on long resumes |

Bias-blind mode is a deliberate trade-off, not a silver bullet: redaction reduces the most direct proxies but cannot remove every latent correlation in free text (e.g. activities, phrasing). That is exactly why it is paired with a **measurement** discipline — the adverse-impact audit — rather than treated as proof of fairness on its own.

---

## 3. Explainability for non-technical stakeholders

A recruiter or HR compliance officer must be able to understand *why* the system ranked a candidate where it did, without reading model internals. Every `/screen` response returns a full, serializable `AgentState` audit trail. Explanations are layered:

```
DECISION: REVIEW   (score 0.61 · confidence 0.74 · category INFORMATION-TECHNOLOGY)
├─ Matched skills:   Python, SQL, Docker, FastAPI            ← what supported the score
├─ Gaps (required):  Kubernetes (missing), 5y exp (3y found) ← what held it back
├─ Evidence:         JD line ↔ resume span citations         ← traceable to source text
├─ Rationale:        plain-language summary of the above
└─ Trace:            per-tool latency + model_versions       ← reproducibility / audit
```

- **Evidence-cited rationale.** The matcher returns score *components* (`0.5·semantic + 0.4·skill_overlap + 0.1·experience`) and links each claim back to specific JD requirements and resume spans — no opaque single number.
- **Matched skills and gaps.** The gap-analysis tool lists required-vs-present skills with severity, so a "REVIEW" or "REJECT" is always accompanied by the concrete missing requirement, expressed in human terms.
- **SHAP** on the classifier (and surfaced top skills/sections per score) exposes which inputs drove a category or fit decision — included specifically for **HR compliance** and contestability, so a candidate's challenge can be answered with the actual feature attributions.
- **Clarifying questions.** When the model is uncertain (ambiguous category within δ, a must-have possibly present under a synonym, an unreadable section), the agent emits targeted questions and routes to **CLARIFY** rather than guessing — uncertainty is surfaced, not hidden.

The design goal: a non-technical reviewer can defend or overturn any single decision using only the rationale, matched-skills list, gaps, and evidence citations in the response.

---

## 4. Potential misuse and safeguards

A tool that ranks people is dual-use. We name the foreseeable abuses explicitly and pair each with a structural safeguard.

| Misuse | Safeguard |
|---|---|
| **Illegitimate auto-rejection** — wiring the API to silently reject at scale with no human review | No irreversible auto-reject in the policy; the ambiguous band routes to **REVIEW**; **human-in-the-loop** is the documented operating mode; decisions are logged and contestable |
| **Surveillance / function creep** — repurposing parsed PII or storing resumes indefinitely | **Presidio redaction pre-storage and pre-LLM**; consent + **retention / auto-delete** policy; encryption at rest; audit logs; default deployment makes **zero paid API calls** and an optional local-LLM (Ollama) path keeps resumes inside the org |
| **Scraping** — bulk-ingesting candidate data without consent, or redistributing datasets | Research-only posture; the **undeclared-license matching dataset is flagged before any redistribution**; auth (API key / JWT) + rate limiting on every endpoint |
| **Gaming the model** — keyword-stuffing to beat substring matching | Semantic matching + ESCO / SkillNER canonicalization instead of naive substring matching, so synonyms are credited but stuffing is not rewarded |
| **Hidden admin access** | **Never hard-code admin credentials** (an explicit fix over the reference system); secrets only via environment / secret store |

### Operating principles (summary)

1. **Assist, never auto-reject.** The system ranks and explains; a human owns every adverse decision.
2. **Measure fairness, don't assume it.** Adverse-impact ratio is a gating metric; bias-blind mode is necessary but not sufficient.
3. **Explain in human terms.** Every decision ships with matched skills, gaps, evidence citations, and SHAP attributions.
4. **Minimize and protect data.** Redact PII early, retain briefly, encrypt at rest, keep processing local by default.
5. **Stay contestable and auditable.** Full per-decision trace, versioned thresholds, and reproducible (seed=42) evaluation.

---

**Bottom line.** The system is engineered so that its fastest, cheapest default path is also its most responsible one: CPU-only, rule-based, zero external API, PII redacted, fairness measured, and no decision made about a person that a person cannot see, understand, and overturn.

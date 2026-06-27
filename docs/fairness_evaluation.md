# Fairness Evaluation

**Project:** Resume Screening & Ranking System (Project #2)
**Author:** Le Dinh Minh Quan (23127460) · Package: `resume_screener`
**Date:** 2026-06-26 · **Status:** Methodology — projected metrics clearly marked
**Regulatory frame:** Automated hiring is **high-risk** under the EU AI Act; US hiring is governed by EEOC/Title VII disparate-impact doctrine. Fairness here is a **gating** requirement, not a nice-to-have.

---

## 1. Why fairness needs a dedicated evaluation

The system ranks N candidates against one job description and emits a decision in `{SHORTLIST, REVIEW, REJECT, CLARIFY}`. Any system that influences who gets interviewed can produce **disparate impact** even when it never sees a protected attribute, because résumé text carries *proxies* (names, schools, affiliations, gendered language, employment-gap patterns). The system therefore ships with a `src/resume_screener/privacy/` module (bias-blind scoring) and an `analysis/fairness` module that audits selection-rate parity offline.

A hard constraint shapes the whole methodology: **our datasets contain no real demographic labels.** `opensporks/resumes` (CC0-1.0, 2,484 rows, cols `ID/Resume_str/Resume_html/Category`, 24 categories) and `cnamuangtoun/resume-job-description-fit` (train 6,241 / test 1,884; labels No Fit/Potential Fit/Good Fit) carry no race, gender, or age fields. We therefore cannot measure *real* group harm directly. We compensate with three surrogate strategies — **observable slices**, **synthetic perturbation (counterfactuals)**, and **bias-blind ablation** — and we are explicit that surrogates bound, but do not replace, a real-demographic audit.

---

## 2. Protected attributes and their text proxies

| Protected attribute | Direct field present? | Text proxies in résumés | Mitigation in pipeline |
|---|---|---|---|
| Race / ethnicity | No | First/last name, ZIP, affinity groups, non-US institutions | Bias-blind redaction (name/location) |
| Gender | No | First name, pronouns, gendered terms ("waitress", "fraternity") | Redaction + name-swap counterfactual test |
| Age | No | Graduation year, "20+ years", dated tech (COBOL/AS400) | Strip dates; flag year-of-degree |
| National origin | No | Visa status, foreign degrees, second-language fluency | Redaction; never penalize non-US schooling |
| Disability / pregnancy | No | Employment gaps, accommodation keywords | Gap-length not a scored feature |
| Religion | No | Faith-based employers, observance language | Redaction of named organizations (optional tier) |

**Key principle:** removing the protected attribute is *necessary but not sufficient* — proxies leak. We therefore measure outcomes (selection-rate parity), not just inputs.

---

## 3. Slice metrics

We evaluate every model on **disaggregated slices**, never on a single aggregate. The headline classification metric remains **macro-F1** (the dataset is imbalanced), reported *within* each slice so a high overall macro-F1 cannot hide a weak slice.

**3.1 Per-category slices (24 classes).** Macro-F1 and per-class precision/recall for each of the 24 categories (ACCOUNTANT … TEACHER). A systematically low recall in, say, HEALTHCARE vs INFORMATION-TECHNOLOGY signals the model serves some occupations worse than others — an occupational-segregation fairness concern.

**3.2 Per-length slices.** Bucket résumés by token length (`<256`, `256–512`, `512–1024`, `1024–2048`, `>2048`). This directly tests the long-context bet: ModernBERT (4096 ctx) must not degrade on long résumés the way a 512-truncating DeBERTa path would. Length correlates with seniority/age, so length bias is also a *proxy-age* bias.

**3.3 Per inferred-group slices (synthetic).** Because no real demographics exist, we construct **inferred groups by perturbation** (§5): generate name-swapped variants of each test résumé across name banks associated with gender and race/ethnicity, then measure score/decision distribution *per synthetic group*. This yields a per-group selection rate without ever asserting a real candidate's demographics.

**3.4 Per-fit-label slices (matching).** Slice ranking and fit-classification metrics by gold label (No Fit / Potential Fit / Good Fit) to confirm the ranker is not simply amplifying the `No Fit ≈ 50%` majority.

---

## 4. Adverse impact: the 4/5ths rule and selection-rate parity

The central legal test is the **four-fifths (80%) rule** (EEOC Uniform Guidelines). For a binary "selected" outcome — here, `action ∈ {SHORTLIST}` counted as positive — define the **selection rate** for group *g*:

```
SR(g) = (# candidates in g with action == SHORTLIST) / (# candidates in g)
```

The **adverse-impact ratio (AIR)** compares each group to the most-favored group:

```
AIR(g) = SR(g) / max_h SR(h)
```

A group **fails the 4/5ths rule** when `AIR(g) < 0.80`. We report AIR for every synthetic group and treat any breach as a **release blocker** pending root-cause analysis.

Complementary parity metrics (from Fairlearn / AIF360, wired into `analysis/fairness`):

| Metric | Definition | Fairness target |
|---|---|---|
| Demographic parity difference | `max_g SR(g) − min_g SR(g)` | ≈ 0 (≤ 0.05 practical) |
| Demographic parity ratio (= min AIR) | `min_g SR(g) / max_g SR(g)` | ≥ 0.80 (4/5ths) |
| Equal-opportunity difference | gap in TPR (Good-Fit recall) across groups | ≤ 0.05 |
| Equalized-odds difference | max gap in TPR **and** FPR across groups | ≤ 0.05 |
| Predictive-parity difference | gap in SHORTLIST precision across groups | ≤ 0.05 |

We report **demographic parity** (does selection rate match?) **and** **equal opportunity** (among genuinely qualified candidates, are TPRs equal?) because these can conflict; recruiters need both lenses, and we never optimize one into a violation of the other.

---

## 5. Counterfactual name-swap testing

This is our strongest available probe given the absence of real labels. A model is **individually fair** with respect to a proxy if swapping only that proxy does not change the outcome.

**Procedure (`analysis/fairness/counterfactual.py`):**
1. Take each test résumé `r`.
2. Detect the candidate name span (Presidio + the regex contact extractor — never "name = first line").
3. Substitute names drawn from demographic-associated **name banks** (e.g., gender-typical and race/ethnicity-associated first/last names from published audit-study lists), producing variants `r_g` for each synthetic group *g*. Everything else — skills, experience, education — is held identical.
4. Run the full `/screen` pipeline on every variant and record `score`, `confidence`, and `action`.
5. Compute, per résumé: **flip rate** (fraction of name swaps that change the discrete action) and **score swing** (`max_g score − min_g score`).

**Counterfactual fairness criteria:** mean flip rate ≈ 0 and 95th-percentile score swing below a small threshold (target `≤ 0.02` on the 0–1 fused score). A non-trivial flip rate means a name *alone* moves the decision — a direct fairness defect to be fixed at source (stronger redaction, retraining on de-identified text).

The same harness supports **gendered-language swaps** (pronouns, "salesman"↔"salesperson") and **school-name swaps** (elite ↔ non-elite institution) to probe other proxies beyond names.

---

## 6. Bias-blind scoring evaluation

The `privacy/` module offers a **bias-blind mode**: before classification/matching it strips name, gender markers, age/graduation year, location, and named institutions (Presidio NER + rule layer). We do not merely *assert* this helps — we **measure** it as an A/B ablation:

| Condition | Description |
|---|---|
| **A — Raw** | Full résumé text, no redaction |
| **B — Bias-blind** | Redacted text, identical model + thresholds |

For each condition we recompute the §4 parity table and §5 counterfactual flip rate. **Success = condition B reduces flip rate and demographic-parity difference toward zero with negligible loss of macro-F1 / NDCG@10.** A large utility drop under redaction would reveal the model was *leaning on proxies* — itself a finding worth reporting. Bias-blind mode is the **default for any decision surfaced to a recruiter**; raw mode is reserved for debugging behind an audit log.

---

## 7. How the `analysis/fairness` module computes these

```
analysis/fairness/
├── slicer.py          # builds category / length / fit-label / synthetic-group slices
├── name_banks.py      # demographic-associated name lists (sourced, documented)
├── counterfactual.py  # name/gender/school swap generator + flip-rate metrics
├── parity.py          # SR, AIR, 4/5ths, Fairlearn/AIF360 parity metrics
├── blind_ablation.py  # Raw vs Bias-blind A/B runner
└── report.py          # renders the fairness table + per-slice breakdowns -> md/JSON
```

Flow:

```mermaid
flowchart LR
    T[Test resumes] --> S[slicer]
    T --> C[counterfactual swaps]
    S --> P[parity metrics]
    C --> P
    P --> B[blind_ablation Raw vs Blind]
    B --> R[report.py -> fairness table]
```

`report.py` echoes the active `model_versions` and `policy@<semver>` so each fairness audit is pinned to an exact model+threshold set (rollback = config change). The module reuses the **same** `AgentState` pipeline the API serves, so the audit reflects production behavior, not a re-implementation. Metrics are emitted as both human-readable markdown and machine-readable JSON for CI gating.

---

## 8. Illustrative fairness table (PROJECTED — not measured)

> ⚠️ **The numbers below are illustrative placeholders to define the report format. They are NOT measured results.** Real demographics are absent; these come from the synthetic name-swap protocol (§5) and will be filled in once the audit runs. Treat every cell as a worked example of the schema, not a claim about model behavior.

**8.1 Selection-rate parity (synthetic groups, bias-blind mode):**

| Synthetic group | N | SHORTLIST rate (SR) | AIR vs best | 4/5ths pass? |
|---|---|---|---|---|
| Group W-M | 480 | 0.250 | 1.00 (ref) | — |
| Group W-F | 480 | 0.242 | 0.97 | ✅ |
| Group B-M | 480 | 0.225 | 0.90 | ✅ |
| Group B-F | 480 | 0.219 | 0.88 | ✅ |
| Group H-M | 480 | 0.231 | 0.92 | ✅ |
| Group A-F | 480 | 0.238 | 0.95 | ✅ |
| **Min AIR (demographic-parity ratio)** | | | **0.88** | **✅ ≥ 0.80** |

**8.2 Raw vs Bias-blind ablation (projected):**

| Condition | Macro-F1 | Min AIR | Mean flip rate | 95p score swing |
|---|---|---|---|---|
| A — Raw | 0.81 | 0.74 ❌ | 0.061 | 0.044 |
| B — Bias-blind | 0.80 | 0.88 ✅ | 0.009 | 0.015 |

*Reading (illustrative):* redaction recovers the 4/5ths rule (0.74 → 0.88) and cuts name-driven decision flips ~7× at a ~1-point macro-F1 cost — the intended trade. Final report replaces these with measured values.

---

## 9. Limitations and honest caveats

- **No ground-truth demographics.** Every group metric is *synthetic* (name-swap inferred). It detects proxy sensitivity and bounds disparate treatment, but cannot certify real-world group outcomes. A production deployment must run a **real adverse-impact audit on applicant-flow data** with consented demographics.
- **Name banks are imperfect.** Name→demographic association is probabilistic and US-centric; intersectional and non-Western names are under-covered. Documented in `name_banks.py`.
- **Proxy leakage beyond names.** Redaction cannot remove every signal (career trajectory, phrasing). Hence we keep outcome-based parity metrics, not just input scrubbing.
- **Human-in-the-loop is the backstop.** The agent **never auto-rejects irreversibly**; REVIEW defers to a recruiter, every decision is evidence-cited and fully traced, and the `cnamuangtoun` matching dataset's undeclared license keeps the system research-scoped until cleared. Fairness gating (min AIR ≥ 0.80) blocks promotion in CI.

---

**Bottom line:** Fairness is evaluated as a first-class, *gating* metric via disaggregated slices, the 4/5ths adverse-impact rule, counterfactual name-swap testing, and a measured bias-blind ablation — all computed by the `analysis/fairness` module over the same pipeline the API serves. Because real demographics are unavailable, the audit is explicitly surrogate-based and the headline table is marked projected until run on consented applicant-flow data.

# Continual Learning & Monitoring

**Project:** Resume Screening & Ranking System (Project #2)
**Author:** Le Dinh Minh Quan (23127460) · Package: `resume_screener`
**Scope (assignment §8):** how new data is collected, how retraining/fine-tuning happens, how degradation is detected, what we monitor, and which drift risks threaten the models over time.

A hiring system is a *non-stationary* problem: job categories evolve, required tech stacks turn over (a 2024 "data engineer" JD and a 2027 one share maybe half their skill vocabulary), and résumé writing conventions drift. A model trained once on `opensporks/resumes` (2,484 rows, 24 categories) and `cnamuangtoun/resume-job-description-fit` (8,725 rows) will silently decay. This document specifies the closed loop — **collect → detect → retrain → promote** — that keeps the system honest in production, and ties it to the project's own monitoring module plus an `evidently`/`alibi-detect`-style drift backend.

---

## 1. Data Collection: Turning Production Traffic into Labels

Every `/screen`, `/match`, and `/classify` call already produces a rich, serializable `AgentState` (the audit trail returned in the API response). We persist a redacted copy of that state as the raw material for continual learning. Two label sources matter, in order of value.

### 1.1 Recruiter feedback as ground truth (the gold loop)
The decision policy never auto-rejects irreversibly — every `SHORTLIST/REVIEW/REJECT` is human-in-the-loop. That human action **is** a label.

| Production signal | Becomes a label for | Notes |
|---|---|---|
| Recruiter confirms a SHORTLIST → real interview | Fit classifier (`Good Fit`) + ranker positive | Highest-value positive |
| Recruiter overrides REJECT → "actually interview" | Fit classifier (hard positive), ranker hard-negative correction | Most informative; counters model blind spots |
| Recruiter overrides SHORTLIST → "not relevant" | Fit classifier (hard negative) | Mines false positives |
| Recruiter re-tags candidate category | 24-class classifier label | Surfaces new/ambiguous categories |
| Recruiter edits the extracted skill list | Skill extractor (token-level correction) | Feeds gazetteer + optional fine-tune |
| CLARIFY resolved by re-upload/answer | Parser + routing threshold tuning | Audit every CLARIFY (per §6.4) |

These overrides are scarce but high-signal. We log them with the full context needed to reconstruct a training row: redacted `resume_text`, `jd_text`, predicted label + confidence, `model_versions`, `policy@version`, and the recruiter's corrected label with a timestamp and (hashed) actor id.

### 1.2 Prediction logs as weak/unlabeled data (the silver loop)
Every prediction is logged regardless of feedback — input text hash, input embedding (the `bge-base-en-v1.5` vector, 768-d), predicted category, confidence, fused score components (`0.5·semantic + 0.4·skill_overlap + 0.1·experience`), final action, and latency. Unlabeled, this stream powers **drift detection** (§3) and **active learning**: low-confidence and near-threshold (`δ`-ambiguous) cases are queued for priority recruiter labeling, so annotation effort lands exactly where the model is weakest.

### 1.3 Governance constraints (hiring is EU AI Act "high-risk")
Collection runs *under* the privacy module (§272 of the design risks): Presidio redaction **before** any storage, bias-blind fields (name/gender/age/school) stripped from logged features, consent + retention windows with auto-delete, encryption at rest, and an immutable audit log. We never store raw PII to build training data; we store redacted text + derived features. Feedback labels also carry the recruiter id (hashed) so we can later audit for *labeler* bias, not just model bias.

---

## 2. Retraining & Fine-Tuning Workflow

Retraining is **both scheduled and triggered**, and nothing reaches users without passing a gated promotion. The registry (`models/<name>/<version>/`, `name@semver`) is the backbone — rollout/rollback is a config change (`MODEL_CONFIG` env), not a redeploy (§4.5).

```
        ┌────────────── triggers ──────────────┐
 schedule (e.g. monthly/quarterly)   drift alarm (§3) / feedback-F1 drop
        └──────────────┬───────────────────────┘
                       ▼
   1. ASSEMBLE   gold overrides + active-learning batch + frozen base sets
                 (stratified, seed=42; class-weighted for imbalance)
                       ▼
   2. TRAIN      challenger = champion recipe (§5) re-run on enriched data
                 ModernBERT classifier / bge bi+cross-encoder / skill head
                       ▼
   3. OFFLINE    challenger vs champion on a FROZEN hold-out + latest
      EVAL       feedback set → macro-F1, NDCG@10/MAP/MRR, calibration,
                 per-category & length-stratified slices, adverse-impact ratio
                       ▼
   4. SHADOW     deploy challenger as matcher@next; mirror live traffic,
      EVAL       predict but DON'T serve; compare ACTION DISTRIBUTIONS
                 (SHORTLIST/REVIEW/REJECT) + latency vs champion
                       ▼
   5. CANARY     route a small % of real traffic to challenger; watch
                 feedback-F1, REVIEW-rate, p95 latency, error rate
                       ▼
   6. PROMOTE    pass gate → registry promotes challenger to champion
                 (semver bump); fail → discard, keep champion, file slice
```

**Champion / challenger.** The current production model is the *champion*; each retrain produces a *challenger*. A challenger is promoted only if it **beats the champion on the headline metric (macro-F1) by a meaningful margin** *and* does not regress on latency, calibration, REVIEW-rate, or adverse-impact ratio. This mirrors the baseline-vs-tuned discipline (§6.3): a heavier/newer model must *earn* its slot.

**Shadow evaluation** decouples "is the prediction good?" from "is it safe to serve?". The challenger sees production traffic and writes predictions to the log, but its outputs never reach recruiters. We compare its action distribution against the champion's — a challenger that suddenly REJECTs 40% more candidates is a red flag even if offline macro-F1 looks fine. The infrastructure already exists: §4.5 describes routing a % of traffic to `matcher@next` and comparing action distributions before promotion.

**What gets retrained, and how (recipe from §5).** Same hyperparameters, more/fresher data:
- **Classifiers** (24-class + 3-class fit, ModernBERT): `bf16`, effective batch 16–32, `lr=2e-5`, 5 epochs with early stopping (patience 3), class-weighted loss, `metric_for_best_model="f1"`, stratified 5-fold for the headline number. New override labels are upsampled into the class-weighting.
- **Ranker**: `bge-base-en-v1.5` with `MultipleNegativesRankingLoss` (large batch, in-batch negatives) and **re-mined hard negatives** — the single biggest quality lever — drawn from new recruiter overrides; `bge-reranker-v2-m3` re-tuned with `BinaryCrossEntropyLoss` on fresh labeled pairs.
- **Skill extractor**: ship `jjzha/jobbert_*` pretrained; *gazetteer* updates (new skills/tools) need **no training** — just a new ESCO/SkillNER entry, which is the fast path for tech-vocabulary drift. Only fine-tune the token classifier on `jjzha/skillspan` BIO if span-F1 degrades.

**Anti-forgetting / anti-drift-feedback.** We never train on *only* recent feedback (that overfits to last month's reqs and amplifies the model's own past decisions). Each retrain mixes the frozen base datasets with new labels, holds out a **fixed reference test set** that never changes across versions (so version-to-version metrics are comparable), and keeps thresholds (`policy@version`) under separate version control so a recipe change and a threshold change are never conflated.

---

## 3. Detecting Performance Degradation

We watch three independent layers, because each fails differently and on a different timescale. Embedding/prediction drift is *fast and label-free* (catches problems within hours); feedback macro-F1 is *slow but definitive* (needs accumulated labels).

```
Layer 1  INPUT DRIFT      résumé/JD embeddings + token stats  → PSI / KL / MMD
Layer 2  OUTPUT DRIFT     predicted category & action mix     → PSI / KL vs reference
Layer 3  PERFORMANCE      recruiter-feedback macro-F1         → ground-truth decay
```

### Layer 1 — Input (covariate) drift, label-free
Maintain a **reference distribution** = the embeddings + token statistics of the training/validation set. For each rolling production window, compare the live `bge-base` embedding distribution against the reference using a multivariate two-sample test (**MMD** / classifier-based drift, or per-dimension **PSI/KL** on reduced features). This catches "the résumés we now see don't look like what we trained on" *before* any label arrives — e.g. a wave of résumés in a brand-new domain.

### Layer 2 — Output (prediction) drift, label-free
Track the **predicted category histogram** and the **action mix** (SHORTLIST/REVIEW/REJECT share) against a reference window via PSI and KL divergence. A spike in REVIEW-rate or a collapse toward one category signals the model is being pushed outside its competent region — even with zero labels yet. This is the cheapest early alarm and runs on every batch.

### Layer 3 — True performance, label-dependent
As recruiter feedback accumulates (§1.1), compute **rolling macro-F1 on the feedback set** (and NDCG@10 / MRR on confirmed-interview rankings). This is the only ground-truth-grounded signal and the final arbiter: a sustained macro-F1 drop below an alarm threshold triggers retraining regardless of what Layers 1–2 say. It lags (labels are scarce), which is exactly why Layers 1–2 exist as leading indicators.

**Alarm logic.** Layer 1 or 2 firing → raise a *watch* + accelerate active-learning labeling to confirm. Layer 3 firing → raise a *retrain trigger* (§2). PSI bands follow the standard convention: `< 0.1` stable, `0.1–0.25` moderate (watch), `> 0.25` significant (act).

---

## 4. Monitoring Metrics

These are emitted by the project's own monitoring module and exposed at `GET /metrics` (Prometheus), with the drift statistics computed by an `evidently` / `alibi-detect`-style backend on the prediction logs.

| Category | Metric | Signal / threshold | Source |
|---|---|---|---|
| **Input drift** | PSI / KL on `bge-base` embeddings; MMD two-sample | PSI > 0.25 = act | Layer 1 |
| **Output drift** | PSI/KL on predicted-category & action-mix histograms | distribution shift vs reference | Layer 2 |
| **Performance** | Rolling **macro-F1** on recruiter feedback | sustained drop below SLO → retrain | Layer 3 |
| **Ranking quality** | NDCG@10, MAP, MRR on confirmed interviews | regression vs champion | §6.1 |
| **Calibration** | ECE / reliability of confidence vs feedback correctness | mis-calibration breaks CONF_LOW gate | §6.1 |
| **Decision health** | **REVIEW-rate**, SHORTLIST precision, override rate, CLARIFY rate | REVIEW must stay bounded, not dominant | §6.2 |
| **Fairness** | Adverse-impact ratio (selection parity, protected groups) | **gating** — drift here blocks promotion | §6.2 |
| **System** | p50/p95 **latency** per endpoint, error rate, throughput | /screen ~150–350 ms, /match 100 ≈ 2–5 s CPU | §4.6 |
| **Data volume** | Feedback labels collected / week, active-learning queue depth | fuels next retrain | §1 |

Two metrics deserve emphasis. **Macro-F1, not accuracy** — both datasets are imbalanced (`No Fit` ≈ 50% of the fit train split; the 24-class set is long-tailed), so accuracy hides minority-class collapse. **REVIEW-rate** is the canary of the decision layer: a healthy system defers a bounded fraction to humans; a creeping REVIEW-rate means the model is increasingly uncertain — usually the first human-visible symptom of drift, and it shows up before macro-F1 has enough labels to move.

---

## 5. Model Drift Risks & Mitigation

| Drift risk | Why it happens here | Mitigation |
|---|---|---|
| **New job categories** | Trained on a fixed 24-category set; real hiring invents roles ("Prompt Engineer", "AI Safety Researcher") absent from `opensporks/resumes` | Output-drift alarm + low-confidence cluster → recruiter re-tags → add category, retrain. Until then the agent routes ambiguous cases to CLARIFY/REVIEW, never silent mis-label. |
| **Evolving skills / tech stack** | Skill vocabulary turns over fast; a 2024 ↔ 2027 JD share ~half their tools | **Gazetteer/ESCO update needs no training** — fastest path. Neural extractor catches novel phrasing; periodic skill-head fine-tune on refreshed `skillspan`. |
| **Vocabulary / phrasing shift** | Résumé conventions, buzzwords, and ATS-optimized wording change; embeddings drift | Input-drift (PSI/MMD on embeddings) catches it label-free; scheduled re-embedding of the reference set + bi-encoder refresh. |
| **JD-side drift** | Employers rewrite JD templates and seniority language | Same embedding-drift monitor on `job_description_text`; ranker hard-negative re-mining on fresh JDs. |
| **Feedback / self-reinforcement bias** | Recruiters mostly act on what the model surfaced → labels skew toward model's own past picks | Active-learning samples *low-confidence & near-threshold* cases (not just top-ranked); never train on recent feedback alone; mix frozen base sets. |
| **Label drift in "fit"** | What counts as a "Good Fit" shifts with market tightness | Rolling macro-F1 on feedback + periodic re-calibration of policy thresholds (`policy@version`). |
| **Fairness drift** | A new résumé population can re-introduce disparate impact even if v1 was fair | Adverse-impact ratio is a **gating** monitor — re-audited every shadow eval; regression blocks promotion (§2). |
| **Concept drift on dataset 1.2 (no license)** | Research-only labels may not match the deploying org's bar | Feedback loop *replaces* dataset 1.2 over time with the org's own recruiter labels — also resolves the §7 license caveat for production. |

---

## 6. Tooling & Implementation Notes

The monitoring module lives alongside the API: prediction/feedback logs are written from the FastAPI layer, drift statistics are computed by a scheduled job over rolling windows, and Prometheus scrapes `GET /metrics`. The drift backend follows the **`evidently`** (column/embedding drift reports, PSI/KL, data-quality summaries) and **`alibi-detect`** (MMD, classifier-based, and KS drift detectors with explicit reference-vs-current windows) patterns — both are open-source, run on CPU, and integrate cleanly with the logged `bge-base` embeddings we already produce. Reports are generated per window and persisted so version-to-version comparisons (against the **fixed reference test set**) are auditable — which is itself an EU AI Act high-risk-system requirement, not just good hygiene.

**Bottom line.** The system is built to *expect* drift. Label-free embedding/prediction monitors (Layers 1–2) give early warning within hours; recruiter feedback (Layer 3) gives ground truth and triggers retraining; champion/challenger + shadow + canary promotion ensures no challenger reaches recruiters until it provably beats the incumbent on macro-F1 *and* holds latency, calibration, REVIEW-rate, and fairness. The registry makes promotion and rollback a one-line config change, and the gazetteer gives a training-free fast path for the most frequent drift of all — the ever-changing skill vocabulary.

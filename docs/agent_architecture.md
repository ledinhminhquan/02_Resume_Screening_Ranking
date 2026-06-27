# Agentic AI Component

**Project:** Resume Screening & Ranking System (Project #2)
**Author:** Le Dinh Minh Quan (23127460) · Package: `resume_screener`
**Scope of this doc:** Assignment §7 — the agentic layer that turns a pipeline of trained models into a decision-making agent.

---

## 1. What makes this "agentic"

The system is not a single forward pass. It is a **deterministic state machine** that calls trained models as *tools*, inspects their intermediate outputs, and **branches at three explicit decision points** before emitting a recruiter-facing action (`SHORTLIST` / `REVIEW` / `REJECT` / `CLARIFY`). The agent decides *which tools to run, with which configuration, and what to do with the result* — that control flow is the agentic contribution, distinct from the underlying ML.

Two design commitments shape everything below:

1. **Zero-paid-API by default.** The default orchestrator is purely rule-based (`AGENT_BRAIN=rule`) and runs on CPU. An optional Anthropic LLM brain (`AGENT_BRAIN=llm`) is a drop-in upgrade with identical typed I/O — never a hard dependency.
2. **Human-in-the-loop, fully audited.** The agent *assists* ranking; it never auto-rejects irreversibly. Every step writes a `ToolTrace`, and the complete `AgentState` (including model versions and the trace) is returned in the API response as an audit trail.

| Property | Choice |
|---|---|
| Control model | Deterministic finite-state machine (FSM) |
| Default brain | `RuleOrchestrator` (no network, CPU-only) |
| Optional brain | `LLMOrchestrator` (Anthropic SDK), same interface |
| Tool contract | Uniform `run(**kwargs) -> dict`, never raises past orchestrator |
| Audit | `ToolTrace` per call + serializable `AgentState` |
| Decision points | 3 (route, policy, clarify) — all act on model outputs |
| Terminal actions | `SHORTLIST`, `REVIEW`, `REJECT`, `CLARIFY` |

---

## 2. The five tools (uniform contract)

Every capability the agent can invoke is wrapped as a **Tool** with one signature. This uniformity is what lets the orchestrator treat tools as interchangeable, time them, and capture failures without special-casing.

```python
class Tool(Protocol):
    name: str
    version: str                      # e.g. "classifier@modernbert-base-1.2"
    def run(self, **kwargs) -> dict:  # pure-ish; returns a typed dict, never raises
        ...
```

| # | Tool | Input → Output (dict keys) | Backing model (verified) |
|---|---|---|---|
| 1 | `ParserTool` | `bytes` → `{text, meta, ok}` | PyMuPDF / pdfplumber / python-docx / Tesseract OCR |
| 2 | `ClassifierTool` | `text` → `{category, confidence, topk}` | `answerdotai/ModernBERT-base` (149.7M) default; `ModernBERT-large` (395.9M, 8192 ctx) / `deberta-v3-base`; TF-IDF+LogReg floor |
| 3 | `SkillExtractorTool` | `text` → `{skills, knowledge, spans}` | `jjzha/jobbert_skill_extraction` (107.7M) + `jjzha/jobbert_knowledge_extraction` (108M) + ESCO/SkillNER gazetteer |
| 4 | `MatcherTool` | `resume × jd` → `{score, components, evidence, matched_skills}` | retrieve `BAAI/bge-base-en-v1.5` (MIT) + FAISS → rerank `BAAI/bge-reranker-v2-m3` (Apache-2.0); light: `ms-marco-MiniLM-L6-v2` |
| 5 | `GapAnalysisTool` | `jd_required × present` → `{gaps, severity}` | rule-based set diff over canonical (ESCO) skill IDs |

### 2.1 The `ToolTrace` audit record

Each tool invocation is wrapped so that latency and errors are captured rather than thrown. The orchestrator never sees an exception from a tool — it sees a trace entry whose `ok` flag it can branch on.

```python
@dataclass
class ToolTrace:
    tool: str            # tool name
    version: str         # model/tool version string
    ok: bool             # False if the tool degraded/failed
    latency_ms: float    # wall-clock for this call
    input_digest: str    # hash of inputs (PII-safe, no raw text stored)
    output_summary: dict # compact, loggable view (e.g. {category, confidence})
    error: str | None    # message if ok is False
```

```python
def call(tool: Tool, state: "AgentState", **kwargs) -> dict:
    t0 = time.perf_counter()
    try:
        out = tool.run(**kwargs)
        ok, err = True, None
    except Exception as e:                 # belt-and-suspenders: tools shouldn't raise
        out, ok, err = {}, False, str(e)
    dt = (time.perf_counter() - t0) * 1000
    state.trace.append(ToolTrace(tool.name, tool.version, ok, dt,
                                 digest(kwargs), summarize(out), err))
    state.model_versions[tool.name] = tool.version
    return out
```

This gives three guarantees the report cares about: **explainability** (every decision cites the tool outputs that produced it), **latency accountability** (per-stage timings roll up to the §4.6 `/screen` budget of ~150–350 ms), and **graceful degradation** (a failed tool flips `ok=False`, which the policy reads as an uncertainty signal rather than a crash).

---

## 3. The `AgentState` dataclass

A **single mutable `AgentState`** is created per request and threaded through every step. It is the agent's working memory and, once serialized, the API audit payload (`/screen` returns it verbatim).

```python
@dataclass
class AgentState:
    # --- inputs ---
    request_id: str
    raw_bytes: bytes | None = None
    jd_text: str = ""

    # --- intermediate model outputs (the substrate decisions act on) ---
    text: str | None = None
    parsed_ok: bool = False
    category: str | None = None
    category_confidence: float = 0.0
    category_topk: list[tuple[str, float]] = field(default_factory=list)
    resume_skills: list[str] = field(default_factory=list)
    jd_skills_required: list[str] = field(default_factory=list)
    jd_skills_preferred: list[str] = field(default_factory=list)
    match_score: float = 0.0
    match_components: dict = field(default_factory=dict)   # semantic/skill/exp
    evidence: list[str] = field(default_factory=list)
    gaps: list[dict] = field(default_factory=list)         # {skill, severity}

    # --- decision + routing ---
    route_profile: str | None = None      # weighting profile chosen at DP1
    overall_confidence: float = 0.0
    action: str | None = None             # SHORTLIST|REVIEW|REJECT|CLARIFY
    rationale: str = ""
    clarifying_questions: list[str] = field(default_factory=list)

    # --- audit ---
    trace: list[ToolTrace] = field(default_factory=list)
    model_versions: dict = field(default_factory=dict)
    policy_version: str = "policy@1.1"
```

`match_components` carries the fused-score breakdown `score = 0.5·semantic + 0.4·skill_overlap + 0.1·experience` (route-tunable weights), so the rationale can quote *why* a candidate scored as they did, not just the scalar.

---

## 4. The three decision points

The assignment's core agentic requirement is that the agent **acts on the model's own intermediate outputs**. There are exactly three such branch points, each consuming a different model signal.

### DP1 — Route by `(category, confidence)`
After `ClassifierTool`, the orchestrator selects a **matcher weighting profile** and the **skills gazetteer slice** appropriate to the detected job family. An INFORMATION-TECHNOLOGY resume weights `skill_overlap` higher; a SALES resume weights `experience`/semantic higher. If the top-1 vs top-2 confidence margin is within `δ` (ambiguous category), the route is flagged as low-confidence, which feeds DP3.

### DP2 — Policy branch on `(score, confidence, gap-severity)`
After `MatcherTool` + `GapAnalysisTool`, the deterministic policy maps the triple to a terminal action. Thresholds are **versioned config** (`policy@1.1`), not hard-coded magic numbers, so the policy can be tuned and rolled back without redeploy.

### DP3 — Clarifying questions on uncertainty
When confidence is low, a must-have skill is only *possibly* present (matched under a synonym below threshold), or a resume section was unreadable, the agent emits **targeted clarifying questions** instead of a confident verdict. Questions are templated by `rule_questions` (default) or generated by the LLM brain — both return the same `list[str]`.

```text
DECISION POLICY (deterministic; thresholds = versioned config)
---------------------------------------------------------------
if not parsed_ok or len(text) < MIN_CHARS        -> CLARIFY  (re-upload)
elif overall_confidence < CONF_LOW               -> CLARIFY  (targeted Qs)
elif score >= SHORTLIST_HI and no critical gaps  -> SHORTLIST
elif score <  REJECT_LO                           -> REJECT
else                                              -> REVIEW   (human-in-the-loop)
```

`overall_confidence` is a fusion of parse quality, `category_confidence`, and matcher margin — so a model that is *individually* confident but *jointly* shaky still routes to CLARIFY/REVIEW rather than a false SHORTLIST.

---

## 5. Flow diagram

```mermaid
flowchart TD
    A([Request: resume bytes + JD text]) --> P[ParserTool]
    P -->|parsed_ok=False| CQ[CLARIFY: re-upload]
    P -->|text| C[ClassifierTool]
    C --> DP1{DP1 ROUTE\ncategory + confidence}
    DP1 -->|select weighting profile\n+ gazetteer slice| SK[SkillExtractorTool\nresume + JD]
    SK --> M[MatcherTool\nretrieve bge-base + FAISS\nrerank bge-reranker]
    M --> G[GapAnalysisTool\nrequired vs present]
    G --> DP2{DP2 POLICY\nscore + confidence + gaps}
    DP2 -->|score>=HI, no critical gap| SL([SHORTLIST])
    DP2 -->|score<LO| RJ([REJECT])
    DP2 -->|mid-band| RV([REVIEW])
    DP2 -->|conf<CONF_LOW| DP3{DP3 CLARIFY\nuncertainty?}
    DP3 -->|generate questions| CQ2([CLARIFY])
    SL --> R([Return AgentState + trace])
    RV --> R
    RJ --> R
    CQ --> R
    CQ2 --> R
```

ASCII fallback (same control flow):

```text
 bytes+JD ─▶ Parse ─(fail)─▶ CLARIFY
              │
            (text)
              ▼
          Classify ─▶ [DP1 route by category+conf] ─▶ Extract skills (resume+JD)
                                                          │
                                                          ▼
                                                   Match (retrieve→rerank)
                                                          │
                                                          ▼
                                                    Gap analysis
                                                          │
                                            ┌─────────[DP2 policy]─────────┐
                                            ▼            ▼          ▼       ▼
                                       SHORTLIST      REVIEW     REJECT   (conf low)
                                            │            │          │       │
                                            │            │          │   [DP3 clarify]
                                            │            │          │       ▼
                                            └────────────┴──────────┴────▶ CLARIFY
                                                          │
                                                          ▼
                                              Return AgentState + ToolTrace[]
```

---

## 6. Control-loop pseudocode

```python
def screen(raw_bytes: bytes, jd_text: str, orch: Orchestrator) -> AgentState:
    s = AgentState(request_id=new_id(), raw_bytes=raw_bytes, jd_text=jd_text)

    # 1. PARSE -------------------------------------------------------------
    out = call(ParserTool, s, data=raw_bytes)
    s.text, s.parsed_ok = out.get("text"), out.get("ok", False)
    if not s.parsed_ok or len(s.text or "") < MIN_CHARS:
        return finalize(s, action="CLARIFY",
                        questions=orch.questions(s, reason="unparseable"))

    # 2. CLASSIFY ----------------------------------------------------------
    c = call(ClassifierTool, s, text=s.text)
    s.category, s.category_confidence, s.category_topk = (
        c["category"], c["confidence"], c["topk"])

    # 3. DP1 — ROUTE on (category, confidence) -----------------------------
    s.route_profile = orch.route(s)          # picks matcher weights + gazetteer

    # 4. EXTRACT skills (resume + JD) --------------------------------------
    s.resume_skills = call(SkillExtractorTool, s, text=s.text)["skills"]
    jd = call(SkillExtractorTool, s, text=jd_text)
    s.jd_skills_required, s.jd_skills_preferred = jd["required"], jd["preferred"]

    # 5. MATCH (retrieve -> rerank) ----------------------------------------
    m = call(MatcherTool, s, resume=s.text, jd=jd_text, profile=s.route_profile)
    s.match_score, s.match_components, s.evidence = (
        m["score"], m["components"], m["evidence"])

    # 6. GAP ---------------------------------------------------------------
    g = call(GapAnalysisTool, s,
             required=s.jd_skills_required, present=s.resume_skills)
    s.gaps = g["gaps"]

    # 7. DP2 — POLICY on (score, confidence, gaps) -------------------------
    s.overall_confidence = fuse_confidence(s)
    decision = orch.decide(s)                # -> (action, rationale)
    s.action, s.rationale = decision.action, decision.rationale

    # 8. DP3 — CLARIFY on uncertainty --------------------------------------
    if s.action == "CLARIFY":
        s.clarifying_questions = orch.questions(s, reason="uncertain")

    return finalize(s)                        # serializes state + trace to response
```

The loop is **linear and deterministic** — no unbounded planning, no tool-call recursion — which is exactly what a hiring (high-risk) context demands: predictable, auditable, terminating. `orch` is either `RuleOrchestrator` (default) or `LLMOrchestrator`; both expose `route()`, `decide()`, `questions()` returning the same typed objects, so the loop body is brain-agnostic.

---

## 7. Worked example interactions

One JD is fixed for all three candidates:

> **JD (Senior Backend Engineer):** required = `{python, fastapi, postgresql, docker, aws}`, preferred = `{kubernetes, redis}`. 5+ years.

Thresholds (illustrative, `policy@1.1`): `CONF_LOW=0.55`, `SHORTLIST_HI=0.78`, `REJECT_LO=0.40`, `MIN_CHARS=200`.

### Candidate A → **SHORTLIST**

```text
ToolTrace[]:
  parser@pymupdf-1.0      ok  latency=41ms   {chars: 4820}
  classifier@mbert-1.2    ok  latency=88ms   {category: INFORMATION-TECHNOLOGY, conf: 0.93}
  skills@jobbert-1.0      ok  latency=63ms   {skills: [python, fastapi, postgresql,
                                              docker, aws, redis]}
  matcher@bge-rerank-1.0  ok  latency=140ms  {score: 0.86,
                                              components: {sem:0.88, skill:0.92, exp:0.70}}
  gap@rules-1.0           ok  latency=3ms    {gaps: []}

DP1 route  : IT profile  -> skill_overlap weighted up
DP2 policy : score 0.86 >= 0.78  AND  no critical gaps
overall_confidence = 0.91
ACTION     : SHORTLIST
rationale  : "Strong fit (0.86). All 5 required skills present (python, fastapi,
             postgresql, docker, aws) with matched evidence; redis preferred-skill
             bonus. No critical gaps. High category + match confidence."
```

### Candidate B → **REVIEW**

```text
ToolTrace[]:
  parser@pymupdf-1.0      ok  latency=38ms   {chars: 3110}
  classifier@mbert-1.2    ok  latency=85ms   {category: INFORMATION-TECHNOLOGY, conf: 0.81}
  skills@jobbert-1.0      ok  latency=59ms   {skills: [python, flask, mysql, docker]}
  matcher@bge-rerank-1.0  ok  latency=137ms  {score: 0.64,
                                              components: {sem:0.71, skill:0.58, exp:0.55}}
  gap@rules-1.0           ok  latency=3ms    {gaps: [{skill: fastapi, severity: med},
                                              {skill: postgresql, severity: med},
                                              {skill: aws, severity: high}]}

DP1 route  : IT profile
DP2 policy : 0.40 <= score 0.64 < 0.78  -> mid-band
overall_confidence = 0.74
ACTION     : REVIEW
rationale  : "Partial fit (0.64). Adjacent skills present (flask~fastapi, mysql~postgresql)
             but JD requires specific stack; aws missing (high severity). Defer to human
             — strong transferable background, not an auto-match."
```

Here the agent deliberately **does not auto-reject**: the gaps are *adjacent* (Flask vs FastAPI, MySQL vs PostgreSQL), exactly the synonym-class case where a recruiter should adjudicate.

### Candidate C → **CLARIFY**

```text
ToolTrace[]:
  parser@pymupdf-1.0      ok  latency=52ms   {chars: 2240, note: "2 image-only pages,
                                              OCR low-confidence"}
  classifier@mbert-1.2    ok  latency=90ms   {category: ENGINEERING, conf: 0.49,
                                              topk: [(ENGINEERING,0.49),(IT,0.44)]}
  skills@jobbert-1.0      ok  latency=61ms   {skills: [python, "k8s?"], note: "sparse"}
  matcher@bge-rerank-1.0  ok  latency=139ms  {score: 0.58,
                                              components: {sem:0.61, skill:0.40, exp:0.50}}
  gap@rules-1.0           ok  latency=3ms    {gaps: [{skill: aws, severity: high},
                                              {skill: postgresql, severity: med}]}

DP1 route  : category margin |0.49-0.44| = 0.05 < delta  -> ambiguous, low-conf route
DP2 policy : overall_confidence = 0.46 < CONF_LOW (0.55)  -> CLARIFY
DP3 clarify: questions generated
ACTION     : CLARIFY
clarifying_questions:
  1. "Two pages were image-only and OCR was low-confidence — can you re-upload a
      text-based PDF so the full work history is readable?"
  2. "Your background reads as both Engineering and IT (near-tie). Which best
      describes the role you are targeting?"
  3. "We detected 'k8s' — does this mean Kubernetes (a preferred skill for this JD)?
      And do you have AWS experience? It was not found in the readable text."
rationale  : "Low joint confidence: ambiguous category (Eng/IT near-tie), unreadable
             sections, and a possible-synonym must-have (k8s->kubernetes). Asking
             before deciding rather than guessing."
```

Candidate C shows all three decision points firing: DP1 flags the ambiguous category, the unreadable section degrades parse confidence, DP2 routes to CLARIFY on the fused low confidence, and DP3 produces *targeted* questions tied to the specific uncertainties — not a generic "tell us more."

---

## 8. Why this design holds up

| Requirement (§7) | How it is met |
|---|---|
| Agent reasons over model outputs | DP1/DP2/DP3 consume category+confidence, score+gaps, and uncertainty signals — never raw input |
| Tool abstraction | 5 tools, one `run()->dict` contract, `ToolTrace` per call |
| Auditability / HR compliance | Full `AgentState` + trace + `model_versions` returned in every `/screen` response |
| Robustness | Tools never raise past the orchestrator; failures become uncertainty, not crashes |
| No vendor lock-in | `RuleOrchestrator` default (CPU, zero paid API); `LLMOrchestrator` optional, same interface |
| Safety in a high-risk domain | Deterministic, terminating loop; human-in-the-loop REVIEW/CLARIFY; never auto-reject irreversibly |
| Tunability without redeploy | Thresholds + fusion weights are versioned config (`policy@1.1`) |

The agentic layer is therefore the part of the system that earns the word "agent": it chooses tools and configurations, reads its own models' confidence, and knows when to *defer to a human* instead of pretending to be sure.

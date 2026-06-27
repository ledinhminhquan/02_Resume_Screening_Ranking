# Deployment Document

**Project:** Resume Screening & Ranking System (Project #2)
**Author:** Le Dinh Minh Quan (23127460) · Package: `resume_screener`
**Date:** 2026-06-26 · Covers assignment §6 (Deployment)

---

## 1. Overview & Deployment Formats

The system is delivered as a single inference service that fronts the full pipeline spine
(`parse → classify → extract skills → rank vs JD → gap analysis → decision`). It ships in **four
consumption formats** off one codebase, so the same singleton-loaded models serve every channel:

| Format | Surface | Primary use |
|---|---|---|
| **REST API** | FastAPI (`/health /parse /classify /match /screen /batch /metrics`) | Programmatic integration into an ATS / recruiter backend |
| **Web demo** | Gradio app (two tabs: *Single screen*, *Batch rank vs JD*) on HF Space, port 7860 | Human-facing demonstration & manual review |
| **CLI** | `python -m resume_screener.cli screen|match|classify ...` | Local one-off runs, scripting, CI smoke tests |
| **Batch** | `POST /batch` (async job) + worker | High-volume offline screening of many resumes |

The default deployment runs **fully on CPU** with the **rule-based agent** (`AGENT_BRAIN=rule`) and
**zero paid API**. The optional Anthropic LLM brain (`AGENT_BRAIN=llm`) and GPU serving are opt-in
upgrades — never required for a functioning system. FastAPI and Gradio are mounted in **one process
on one port** via `gr.mount_gradio_app(fastapi_app, demo, path="/")`, so API + UI share models.

---

## 2. The Working Inference Pipeline

```
            ┌──────────── one process, models loaded as singletons at startup ───────────┐
 file ────► │  PARSE ──► CLASSIFY ──► ROUTE ──► EXTRACT(resume) ──► MATCH/RANK vs JD ──►  │
 + JD ────► │  (PyMuPDF/  (Modern-    (cat,    EXTRACT(JD)         (bge-base + FAISS      │ ──► AgentState
            │  pdfplumber  BERT)      conf →   (jobbert skill/      retrieve → bge-       │     (action +
            │  /docx/OCR)             profile) knowledge ext.)      reranker rerank)      │      score +
            │                             │                              │                │      gaps +
            │                       GAP ANALYSIS ◄───────────────────────┘                │      rationale
            │                             │                                               │      + trace +
            │                       DECISION POLICY ──► SHORTLIST / REVIEW / REJECT /      │      model_versions)
            │                                            CLARIFY                          │
            └─────────────────────────────────────────────────────────────────────────────┘
```

- **Singletons** are the single biggest latency lever: each model (ModernBERT classifier, `bge-base-en-v1.5`
  bi-encoder, `bge-reranker-v2-m3` cross-encoder, `jobbert_skill_extraction` / `jobbert_knowledge_extraction`)
  is loaded **once at startup** into a shared registry and reused across all requests.
- For **N-candidate ranking**, the JD is embedded **once**; all resumes go through **one batched
  `encode()`**; FAISS returns ANN top-K (~100); `bge-reranker-v2-m3` reranks to top-10. Fused score:
  `score = 0.5·semantic + 0.4·skill_overlap + 0.1·experience`.
- Every response echoes `model_versions` and carries an `X-Request-ID`; the agent's full `ToolTrace`
  (per-stage latency + errors) is returned as an audit trail.

---

## 3. Endpoint Reference

All endpoints accept/return JSON (except file uploads = `multipart/form-data`). Errors use
`{detail, code}`; `model_versions` is echoed on every response.

| Method | Path | Input | Output (key fields) |
|---|---|---|---|
| `GET` | `/health` | — | liveness + readiness + `model_versions` + revision SHAs |
| `POST` | `/parse` | `multipart` file | `{text, meta, latency_ms, model_versions}`; `422 {detail, code:"PARSE_EMPTY"}` |
| `POST` | `/classify` | `{text}` | `{category, confidence, topk, latency_ms, model_versions}` |
| `POST` | `/match` | `{jd_text, resumes:[{id,text}], top_k}` | `{ranking:[{id,score,rank,components,matched_skills,evidence}], jd_skills_required, model_versions}` |
| `POST` | `/screen` | `multipart` file + `jd_text` | full `AgentState` (see below) |
| `POST` | `/batch` | many resumes (async) | `202 {job_id, status, count}`; poll `GET /batch/{job_id}` + `GET /batch/{job_id}/result` |
| `GET` | `/metrics` | — | Prometheus exposition (latency / error / request counts) |

### 3.1 Selected I/O contracts

**`POST /classify`**
```json
// request
{ "text": "Senior data engineer with 6 years ... Spark, Airflow, dbt ..." }
// response
{
  "category": "INFORMATION-TECHNOLOGY",
  "confidence": 0.91,
  "topk": [
    {"label": "INFORMATION-TECHNOLOGY", "score": 0.91},
    {"label": "ENGINEERING", "score": 0.05},
    {"label": "BUSINESS-DEVELOPMENT", "score": 0.02}
  ],
  "latency_ms": 142,
  "model_versions": {"classifier": "modernbert-base@1.0"}
}
```

**`POST /match`** (batch rank N resumes vs one JD)
```json
// request
{
  "jd_text": "We need a backend engineer fluent in Python, FastAPI, PostgreSQL ...",
  "resumes": [{"id": "r1", "text": "..."}, {"id": "r2", "text": "..."}],
  "top_k": 10
}
// response
{
  "ranking": [
    {
      "id": "r2", "rank": 1, "score": 0.84,
      "components": {"semantic": 0.88, "skill_overlap": 0.80, "experience": 0.75},
      "matched_skills": ["python", "fastapi", "postgresql"],
      "evidence": ["... led a FastAPI migration ..."]
    }
  ],
  "jd_skills_required": ["python", "fastapi", "postgresql"],
  "model_versions": {"bi_encoder": "bge-base@1.0", "cross_encoder": "bge-reranker-v2-m3@1.0"}
}
```

**`POST /screen`** returns the full `AgentState`:
```json
{
  "action": "SHORTLIST",
  "score": 0.84,
  "confidence": 0.91,
  "category": "INFORMATION-TECHNOLOGY",
  "route": "it_profile",
  "skills": {"resume": ["python", "fastapi"], "jd_required": ["python", "fastapi", "postgresql"]},
  "gaps": [{"skill": "postgresql", "severity": "minor"}],
  "rationale": "High semantic + skill overlap; one minor preferred-skill gap.",
  "clarifying_questions": [],
  "trace": [{"tool": "ParserTool", "latency_ms": 41, "ok": true}, ...],
  "model_versions": {"classifier": "modernbert-base@1.0", "bi_encoder": "bge-base@1.0",
                     "cross_encoder": "bge-reranker-v2-m3@1.0", "policy": "policy@1.1"}
}
```

`action` is one of **SHORTLIST / REVIEW / REJECT / CLARIFY**. The agent **never auto-rejects
irreversibly** — REVIEW defers to a human; every decision is evidence-cited and traced.

---

## 4. User Interaction Examples

**Health check**
```bash
curl -s http://localhost:7860/health
# {"status":"ok","ready":true,"model_versions":{...},"revision":{"bge-base":"<sha>", ...}}
```

**Classify a resume**
```bash
curl -s -X POST http://localhost:7860/classify \
  -H "Content-Type: application/json" \
  -d '{"text":"Registered nurse, 8 yrs ICU, ACLS certified ..."}'
```

**Rank candidates against a JD**
```bash
curl -s -X POST http://localhost:7860/match \
  -H "Content-Type: application/json" \
  -d '{"jd_text":"Backend engineer: Python, FastAPI, PostgreSQL","resumes":[{"id":"r1","text":"..."},{"id":"r2","text":"..."}],"top_k":10}'
```

**Full agentic screen (file upload + JD)**
```bash
curl -s -X POST http://localhost:7860/screen \
  -F "file=@candidate.pdf" \
  -F "jd_text=Senior ML engineer, PyTorch, MLOps ..."
```

**CLI**
```bash
python -m resume_screener.cli screen --file candidate.pdf --jd jd.txt
python -m resume_screener.cli match  --jd jd.txt --resumes ./resumes/ --top-k 10
```

**Gradio web demo** — open the Space URL (port 7860):
- *Single screen* tab: drop a PDF/DOCX, paste a JD → decision badge + score + rationale + gaps +
  clarifying questions + collapsible trace.
- *Batch rank vs JD* tab: paste a JD, upload many resumes → `gr.Dataframe` of ranked candidates
  (rank, id, score, matched skills). `demo.queue(max_size=32)` provides backpressure.

---

## 5. Latency Targets (CPU)

| Stage | Target |
|---|---|
| Parse (PDF) | 20–60 ms |
| Classify (TF-IDF baseline) | 5–15 ms |
| Skill extract (spaCy) | 30–80 ms |
| SBERT encode (1 doc) | 30–120 ms |
| Match + gap + decide | < 10 ms |
| **`/screen` end-to-end** | **~150–350 ms** |
| **`/match`, 100 resumes** | **~2–5 s** (batched encode) |

> Note: the neural transformer classifier per-forward is heavier than the TF-IDF baseline. To hold
> the 350 ms `/screen` target under the neural classifier, serve it on **GPU**, use **ModernBERT-base**,
> or export to **ONNX/int8**. The TF-IDF + LogisticRegression baseline always meets the target.

**Latency levers:** singletons; **LRU cache** on file-hash parses and text-hash embeddings; ONNX/int8
MiniLM reranker; `run_in_threadpool` for CPU-bound calls; precomputed JD embeddings held in FAISS.

---

## 6. Scalability

- **Singletons** — models loaded once at startup; no per-request load cost.
- **Batched encode** — parse all resumes → collect texts → one `encoder.encode(texts, batch_size=64)`
  (10–50× faster than per-resume on CPU). The JD is embedded once per `/match` call.
- **FAISS ANN** — resumes embedded once into a FAISS index; JD→resume retrieval is approximate top-K
  (~100) instead of brute-force over the full corpus; only the K survivors hit the cross-encoder.
- **Async batch jobs** — small/medium volumes use in-process `BackgroundTasks`; large volumes scale
  out via **Redis/RQ** (or Celery), **idempotent per `resume_id`** so retries don't double-process.
- **Horizontal scale** — the service is stateless between requests (state lives in `AgentState` per
  call + the FAISS index / Redis queue), so replicas scale behind a load balancer; `demo.queue()`
  bounds concurrency per replica.

---

## 7. Model Versioning

- **Registry:** weights pinned as `name@semver` under `models/<name>/<version>/`. The `MODEL_CONFIG`
  env var selects the active set, so **rollback = a config change, not a redeploy**.
- **`model_versions` echo:** every tool exposes a `version`; the orchestrator records all active
  `model_versions` into each `AgentState` and every API response (full provenance per request).
- **Versioned thresholds:** decision-policy thresholds are themselves versioned config (`policy@1.1`),
  so scoring behavior is reproducible and auditable.
- **Pinned revisions:** HF weights are pulled at a fixed **revision SHA** (not `main`) for
  deterministic, reproducible builds.
- **Canary / shadow:** route a **percentage of traffic** to `matcher@next` (shadow = mirror traffic,
  no user impact; canary = small live %) and compare **action distributions** (SHORTLIST/REVIEW/
  REJECT/CLARIFY rates) against the incumbent before promotion.

---

## 8. Docker & Hugging Face Space Deployment

**Space SDK = Docker**, port **7860**. FastAPI is mounted under Gradio so API + UI share one
process/port.

Deployment steps:

1. **Pin model revisions** — record each HF model's revision SHA in `MODEL_CONFIG` (deterministic builds).
2. **Bake models into the image** during `docker build`:
   ```dockerfile
   RUN python -c "from sentence_transformers import SentenceTransformer; \
                  SentenceTransformer('BAAI/bge-base-en-v1.5')"
   # + classifier (ModernBERT) + cross-encoder + jobbert skill/knowledge extractors + spaCy model
   ```
   so cold start is offline-fast; persist `HF_HOME` so the cache survives.
3. **Mount the app:** `gr.mount_gradio_app(fastapi_app, demo, path="/")` (one process, one port 7860).
4. **Expose & run:** `EXPOSE 7860` and launch uvicorn/gradio on `0.0.0.0:7860`.
5. **Secrets:** none required for the default CPU/rule-based deployment. Set the **Anthropic key**
   only if `AGENT_BRAIN=llm`.
6. **Push to the Space:** commit the `Dockerfile` + code; HF Spaces builds and serves automatically;
   `/health` confirms readiness (all models loaded).

```bash
docker build -t resume-screener .
docker run -p 7860:7860 -e AGENT_BRAIN=rule resume-screener
```

---

## 9. Deployment Challenges & Limitations

| Challenge | Mitigation |
|---|---|
| **Neural classifier vs 350 ms CPU target** | ONNX/int8, ModernBERT-base, or GPU serving; TF-IDF baseline always meets target. |
| **Cold start** (large model downloads) | Bake weights into the image; persist `HF_HOME`; pin revision SHAs. |
| **Long resumes > 512 tokens** | ModernBERT native long context (4096); never naive-truncate (resumes back-load skills). |
| **Dataset license caveat (matching, §1.2)** | `cnamuangtoun/resume-job-description-fit` has **no declared license** — research/fine-tune only; **flag before redistribution or production deployment**. |
| **PyMuPDF is AGPL-3.0** | For closed-source distribution, use **pdfplumber** (MIT-friendly) as the primary extractor. |
| **PII / fairness (EU AI Act: hiring is high-risk)** | Presidio redaction pre-storage/pre-LLM; **bias-blind scoring** (strip name/gender/age/school); audit logs; Fairlearn adverse-impact audit; **human-in-the-loop, never auto-reject**; optional local-LLM (Ollama) path so resumes never leave the org. |
| **Single-process scaling ceiling** | Scale out replicas behind a load balancer; offload heavy batch to Redis/RQ workers; `demo.queue(max_size=32)` for backpressure. |
| **Reproducibility / silent model drift** | `model_versions` echoed per response; revision SHAs pinned; canary/shadow before promotion. |

**Bottom line:** the default deployment is CPU-only, zero paid API, rule-based agent, one Docker
container on one port. GPU serving, the Anthropic LLM brain, and Redis/RQ scale-out are clean,
opt-in upgrades that require no architectural change.

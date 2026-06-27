# 🚀 Colab Training Guide (H100 / flexible GPU)

This guide takes you from zero to a trained model + auto-generated report & slides,
using the notebook
[`Resume_Screener_Colab_Training_H100_AUTOPILOT.ipynb`](Resume_Screener_Colab_Training_H100_AUTOPILOT.ipynb).

You only do two manual things: **(1) put the code on GitHub** and **(2) press Run all.**
Everything else (data download, training, evaluation, report/slides) is automated.

---

## Step 1 — Put the project on GitHub (one time)

The notebook clones your repo into Colab. Create a **public** repo and push this folder:

```bash
cd "02_Resume_Screening_Ranking"
git init
git add .
git commit -m "Resume Screening & Ranking System"
git branch -M main
git remote add origin https://github.com/<your-username>/resume-screener.git
git push -u origin main
```

> `models/` and `artifacts/` are git-ignored, so you never push large weights — good.

**Alternative (no GitHub):** upload this whole folder to Google Drive (e.g.
`MyDrive/NLP_Project/resume_screener/repo/`) and set `DRIVE_REPO_DIR` in the notebook
instead of `GIT_REPO_URL`.

---

## Step 2 — Google Drive layout (auto-created)

You do **not** need to pre-create anything except (optionally) the repo copy. On first run
the notebook creates this under your Drive, and **all artifacts persist here** across sessions:

```
MyDrive/
└── NLP_Project/
    └── resume_screener/
        ├── hf_cache/                  # HuggingFace model/dataset cache (survives disconnects)
        └── artifacts/
            ├── data/                  # downloaded + processed datasets
            ├── models/
            │   ├── classifier/latest/ # fine-tuned transformer (+ model_metadata.json)
            │   └── baselines/         # tfidf_logreg.joblib
            ├── runs/                  # eval / benchmark / error-analysis / fairness JSON
            └── submission/
                └── submission-<timestamp>/
                    ├── report.pdf
                    ├── slides.pptx
                    ├── grading_checklist.json
                    └── submission_bundle.zip
```

The `DRIVE_PROJECT_DIR` control (default `NLP_Project/resume_screener`) sets this path.

---

## Step 3 — Open in Colab and run

1. Upload `Resume_Screener_Colab_Training_H100_AUTOPILOT.ipynb` to Colab
   (`File → Upload notebook`), or open it from Drive/GitHub.
2. **Runtime → Change runtime type → GPU.** Prefer **H100**; if it's not available,
   pick **A100 / L4 / T4** — the notebook auto-detects the GPU and adjusts batch size +
   precision (bf16 on H100/A100/L4, fp16 on T4) **without changing model quality**.
3. In the **Controls** cell (cell 0), set:
   - `GIT_REPO_URL` = your repo URL (from Step 1), **or** `DRIVE_REPO_DIR` if you uploaded to Drive.
   - `CLASSIFIER_MODEL` = `answerdotai/ModernBERT-base` (default, best for the small dataset).
     Switch to `answerdotai/ModernBERT-large` for maximum capacity on H100.
   - Leave `RUN_AUTOPILOT = True`.
4. **Runtime → Run all.**

The autopilot (cell 10) will: download data → train the TF-IDF baseline → fine-tune the
transformer (resume-safe) → evaluate vs baseline → benchmark latency → error analysis →
fairness → **generate `report.pdf` + `slides.pptx`** → write the grading checklist.

⏱️ On H100, ModernBERT-base over ~2.5k resumes is typically a few minutes.

---

## Step 4 — If Colab disconnects (no work lost)

Because checkpoints and the HF cache live on Drive, you simply:

1. Reconnect / re-open the notebook.
2. **Runtime → Run all** again.

Training **resumes from the last saved checkpoint** (`get_last_checkpoint`). Steps whose
outputs already exist are skipped. You lose at most the current partial epoch.

---

## Step 5 — Test the trained model

The notebook does this for you in **cells 13a / 13b**:

* **13a** loads the fine-tuned classifier and predicts the category of each sample resume.
* **13b** runs the **full agent** (parse → classify → skills → match → decide) on the
  samples and prints the ranking of candidates against a job description.

To test on **your own** resume, upload a PDF/DOCX to the Colab file browser and run:

```python
from resume_screener.agent.screening_agent import ScreeningAgent
from resume_screener.config import load_config
agent = ScreeningAgent(load_config("configs/train_colab.yaml"))
state = agent.screen(raw_bytes=open("/content/my_resume.pdf","rb").read(),
                     filename="my_resume.pdf",
                     jd_text="Senior ML Engineer, Python, PyTorch, AWS ...")
print(state.action, state.match_score, state.rationale)
print(state.clarifying_questions)
```

Or, locally after downloading the trained model:

```bash
export RESUME_MODEL_DIR=/path/to/artifacts/models
resume-screener screen --resume my_resume.pdf --jd jd.txt --config configs/infer.yaml
```

---

## Step 6 — Collect your deliverables

Cell 14 prints the submission folder. From Drive, download:

```
artifacts/submission/submission-<timestamp>/
├── report.pdf            # 10–15 page report (auto-generated from docs + metrics)
├── slides.pptx           # 12-slide deck
├── grading_checklist.json
└── submission_bundle.zip
```

Submit the **GitHub link** (source code), the **report.pdf** and the **slides.pptx**.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `Set GIT_REPO_URL ...` error in cell 4 | Fill `GIT_REPO_URL` (or `DRIVE_REPO_DIR`) in the Controls cell. |
| H100 unavailable | Pick A100/L4/T4 — the notebook adapts automatically. |
| `bf16` error on T4 | Already handled: the GPU profile switches to fp16 on T4/V100. |
| OOM with ModernBERT-large | Use ModernBERT-base, or set a smaller `MAX_LENGTH` (e.g. 768) in Controls. |
| Slow first run | Models/datasets download once into `hf_cache` on Drive; later runs are fast. |
| Want a quick smoke test | Set `DEBUG_LIMIT = 300` in Controls. |

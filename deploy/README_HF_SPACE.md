# Deploying to a Hugging Face Space (Docker SDK)

This system ships a combined **REST API + Gradio demo** that runs in one process
on port **7860** — exactly what a Hugging Face *Docker* Space expects.

## Steps

1. Create a new Space → SDK = **Docker** → Hardware = CPU (or GPU for the neural classifier).
2. Push this repository's contents to the Space repo. **Copy the YAML block below
   to the top of the Space's `README.md`** (HF reads it as the Space config):

```yaml
---
title: Resume Screening & Ranking System
emoji: 📄
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
license: mit
---
```

3. The Space builds the `Dockerfile` automatically and starts:
   `uvicorn resume_screener.api.app_combined:app --host 0.0.0.0 --port 7860`

4. Once live:
   - Demo UI: `https://<user>-<space>.hf.space/ui`
   - API docs: `https://<user>-<space>.hf.space/docs`
   - Health:   `https://<user>-<space>.hf.space/health`

## Notes

* The default deployment needs **no secrets** and runs the rule-based agent on CPU.
* To enable the optional LLM brain, add a Space secret `RESUME_LLM_API_KEY` and set
  `agent.orchestrator: "llm"` in `configs/infer.yaml`.
* To serve the **fine-tuned** classifier, upload the trained `models/classifier/latest`
  folder to the Space (or pull it from a model repo) and set `RESUME_MODEL_DIR`.

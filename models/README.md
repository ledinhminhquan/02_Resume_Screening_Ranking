# `models/` — trained models & checkpoints

**Nothing in this directory is committed to Git** (see `.gitignore`). Model
weights are large binary artifacts; committing them bloats the repository and
breaks reproducibility. Instead:

* **Training** writes checkpoints here (or to a Drive/`ARTIFACTS_DIR` location on
  Colab). See `configs/train_classifier.yaml -> output_dir`.
* **Inference / the API** loads a model from `RESUME_MODEL_DIR` (env var) or the
  path in `configs/infer.yaml`. If no fine-tuned model is present, the system
  gracefully falls back to the zero-shot / pretrained baseline so the demo always
  runs.

## Expected layout after training

```
models/
├── classifier/
│   └── latest/                 # fine-tuned transformer classifier
│       ├── config.json
│       ├── model.safetensors
│       ├── tokenizer/...
│       ├── label_map.json       # id <-> category name
│       ├── thresholds.json      # (optional) calibrated decision thresholds
│       └── model_metadata.json  # versioning: data, config, metrics, env, git SHA
├── ranker/
│   └── latest/                 # fine-tuned bi-encoder (sentence-transformers)
└── baselines/
    └── tfidf_logreg.joblib      # TF-IDF + Logistic Regression baseline
```

## Downloading a pre-trained release (optional)

If you publish trained weights to the Hugging Face Hub, document the repo id and
add a download snippet here, e.g.:

```bash
python -m resume_screener.cli download-model --repo-id <user>/resume-classifier --out models/classifier/latest
```

This keeps the Git repo small while remaining fully reproducible.

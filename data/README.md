# `data/` — datasets & download scripts

**Large datasets are never committed** (see `.gitignore`). This directory holds
**download / preparation scripts** plus small, redistributable samples only.

## How to get the data

```bash
# Downloads + prepares all datasets into data/raw and data/processed
python data/download_dataset.py --all

# Or a single task:
python data/download_dataset.py --task classification   # resume -> job category
python data/download_dataset.py --task matching          # resume <-> job description fit
python data/download_dataset.py --task skills            # skills taxonomy / NER (optional)
```

The script pulls from the Hugging Face Hub (preferred, no auth required for the
public mirrors) and writes deterministic, **stratified** train/validation/test
splits. The exact dataset identifiers, sizes and licences are documented in
[`../docs/data_description.md`](../docs/data_description.md).

## Layout produced

```
data/
├── download_dataset.py
├── raw/            # untouched downloads (git-ignored)
├── processed/      # cleaned + split parquet/csv (git-ignored)
└── README.md
```

## Privacy note

Resume datasets may contain names, emails and phone numbers. The preprocessing
pipeline (`src/resume_screener/data/parsing.py::anonymize`) strips/masks PII
before any text is used for training, logging or display. See
[`../docs/privacy_robustness.md`](../docs/privacy_robustness.md).

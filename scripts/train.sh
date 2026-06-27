#!/usr/bin/env bash
# Train the baseline + fine-tune the transformer classifier, then evaluate.
set -euo pipefail
CONFIG="${1:-configs/train.yaml}"
python -m resume_screener.cli train-baseline --config "$CONFIG"
python -m resume_screener.cli train          --config "$CONFIG"
python -m resume_screener.cli evaluate       --config "$CONFIG" --split test

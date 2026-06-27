#!/usr/bin/env bash
# One button: train -> evaluate -> analysis -> auto-generate report + slides.
set -euo pipefail
python -m resume_screener.cli autopilot \
  --config "${1:-configs/train.yaml}" \
  --title "Resume Screening & Ranking System" \
  --author "Le Dinh Minh Quan"

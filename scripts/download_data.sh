#!/usr/bin/env bash
# Download + prepare all datasets (cached under $HF_HOME, processed under data/).
set -euo pipefail
python -m resume_screener.cli data --task all

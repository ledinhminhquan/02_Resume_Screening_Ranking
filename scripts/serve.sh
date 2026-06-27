#!/usr/bin/env bash
# Start the REST API (and use configs/infer.yaml so thresholds match training).
set -euo pipefail
python -m resume_screener.cli serve --config "${1:-configs/infer.yaml}" --host 0.0.0.0 --port "${2:-8000}"

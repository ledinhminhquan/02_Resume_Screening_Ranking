# ─────────────────────────────────────────────────────────────────────────────
# Resume Screening & Ranking System — container image.
# Serves the REST API + Gradio demo in one process on port 7860 (HF Space ready).
# CPU image by default (the agent + baselines run on CPU). For GPU serving, use a
# CUDA base image and install the `ml` extra.
# ─────────────────────────────────────────────────────────────────────────────
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface \
    RESUME_ARTIFACTS_DIR=/app/artifacts

# System deps for pdf/docx parsing + builds.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential git curl libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python deps first (better layer caching).
COPY requirements.txt pyproject.toml README.md ./
RUN pip install --upgrade pip && pip install -r requirements.txt

# Copy source + install the package.
COPY src ./src
COPY configs ./configs
COPY app ./app
COPY docs ./docs
RUN pip install -e .

# (Optional) pre-download the light demo models so cold start is offline-fast.
# Comment out to keep the image small and download lazily at runtime.
RUN python -c "from sentence_transformers import SentenceTransformer as S; S('sentence-transformers/all-MiniLM-L6-v2')" || true

EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
  CMD curl -fsS http://localhost:7860/health || exit 1

CMD ["uvicorn", "resume_screener.api.app_combined:app", "--host", "0.0.0.0", "--port", "7860"]

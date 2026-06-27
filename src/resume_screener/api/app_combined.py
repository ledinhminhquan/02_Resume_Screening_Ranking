"""Combined FastAPI + Gradio app for a single-process deployment (HF Space).

The REST API is served at its normal routes (``/health``, ``/match``, ...) and
the Gradio demo is mounted at ``/ui`` so a Hugging Face Space (Docker SDK, port
7860) exposes both the API and an interactive demo from one process.

Run:  uvicorn resume_screener.api.app_combined:app --host 0.0.0.0 --port 7860
"""

from __future__ import annotations

from ..logging_utils import get_logger
from .main import app as fastapi_app

logger = get_logger(__name__)


def _mount_ui(base_app):
    try:
        import gradio as gr
        from .ui import build_demo

        demo = build_demo()
        return gr.mount_gradio_app(base_app, demo, path="/ui")
    except Exception as exc:  # pragma: no cover - UI is optional
        logger.warning("Gradio UI not mounted (%s); REST API still available.", exc)
        return base_app


app = _mount_ui(fastapi_app)


@fastapi_app.get("/")
def _root():
    return {"message": "Resume Screening & Ranking System",
            "api_docs": "/docs", "demo_ui": "/ui", "health": "/health"}


__all__ = ["app"]

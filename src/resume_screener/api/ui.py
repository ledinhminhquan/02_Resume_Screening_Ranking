"""Gradio demo UI (mounted alongside the FastAPI app on a Hugging Face Space).

Two tabs:
  * **Screen one candidate** — upload a resume + paste a JD → the agent's
    decision badge, score, rationale, skill gaps, clarifying questions and the
    full tool trace (audit).
  * **Rank candidates vs a JD** — upload many resumes → a ranked table.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from ..agent.screening_agent import ScreeningAgent, get_agent
from ..config import AppConfig
from ..data.samples import SAMPLE_JD, SAMPLE_RESUMES
from ..logging_utils import get_logger

logger = get_logger(__name__)

_BADGE = {
    "shortlist": "🟢 SHORTLIST",
    "review": "🟡 REVIEW (human-in-the-loop)",
    "reject": "🔴 REJECT (subject to review)",
    "needs_clarification": "🟠 NEEDS CLARIFICATION",
}


def _read_bytes(file_obj) -> tuple:
    if file_obj is None:
        return b"", "resume"
    path = file_obj if isinstance(file_obj, str) else getattr(file_obj, "name", None)
    p = Path(path)
    return p.read_bytes(), p.name


def build_demo(agent: Optional[ScreeningAgent] = None):
    import gradio as gr

    agent = agent or get_agent(AppConfig())

    def screen_fn(resume_file, jd_text, bias_blind):
        raw, name = _read_bytes(resume_file)
        if not raw and not jd_text:
            return "Please upload a resume.", "", "", "", {}
        state = agent.screen(raw_bytes=raw, filename=name, jd_text=jd_text or None,
                             resume_id=name, bias_blind=bool(bias_blind))
        d = state.to_dict()
        badge = _BADGE.get(str(d.get("action")), str(d.get("action")))
        header = (f"### {badge}\n\n"
                  f"**Category:** {d.get('category')} ({d.get('category_conf', 0):.2f}) · route `{d.get('route')}`  \n"
                  f"**Match score:** {d.get('match_score', 0):.2f} · **Confidence:** {d.get('overall_confidence', 0):.2f}")
        gaps = "\n".join(f"- {g['skill']} (severity {g['severity']:.2f})" for g in d.get("gaps", [])) or "_none_"
        qs = "\n".join(f"- {q}" for q in d.get("clarifying_questions", [])) or "_none_"
        return header, d.get("rationale", ""), gaps, qs, d.get("trace", [])

    def rank_fn(jd_text, files):
        if not jd_text or not files:
            return [["—", "Provide a JD and at least one resume", "—"]]
        from ..data.parsing import parse_bytes
        resumes = []
        for f in files:
            raw, name = _read_bytes(f)
            resumes.append({"id": name, "text": parse_bytes(raw, name).text})
        result = agent.rank(jd_text, resumes, top_k=min(20, len(resumes)))
        rows = [[r["rank"], r["id"], f"{r['score']:.3f}", ", ".join(r.get("matched_skills", [])[:6])]
                for r in result["ranking"]]
        return rows

    with gr.Blocks(title="Resume Screening & Ranking System") as demo:
        gr.Markdown("# 📄 Resume Screening & Ranking System\n"
                    "An agentic NLP system: parse → classify → extract skills → rank vs JD → decide. "
                    "Runs fully on CPU with a deterministic agent; upgrades to fine-tuned models when present.")

        with gr.Tab("Screen one candidate"):
            with gr.Row():
                with gr.Column():
                    resume_in = gr.File(label="Resume (PDF / DOCX / TXT)", file_count="single")
                    jd_in = gr.Textbox(label="Job description", lines=8, value=SAMPLE_JD)
                    bias_in = gr.Checkbox(label="Bias-blind scoring (strip name/gender/age)", value=False)
                    screen_btn = gr.Button("Screen candidate", variant="primary")
                with gr.Column():
                    out_badge = gr.Markdown()
                    out_rationale = gr.Textbox(label="Rationale", lines=3)
                    out_gaps = gr.Markdown(label="Skill gaps")
                    out_qs = gr.Markdown(label="Clarifying questions")
                    out_trace = gr.JSON(label="Audit trace (tool calls)")
            screen_btn.click(screen_fn, [resume_in, jd_in, bias_in],
                             [out_badge, out_rationale, out_gaps, out_qs, out_trace])

        with gr.Tab("Rank candidates vs a JD"):
            jd_in2 = gr.Textbox(label="Job description", lines=6, value=SAMPLE_JD)
            files_in = gr.File(label="Resumes (multiple)", file_count="multiple")
            rank_btn = gr.Button("Rank candidates", variant="primary")
            out_table = gr.Dataframe(headers=["Rank", "Candidate", "Score", "Matched skills"],
                                     label="Ranked candidates", wrap=True)
            rank_btn.click(rank_fn, [jd_in2, files_in], [out_table])

        gr.Markdown("> ⚖️ Decisions are advisory and human-in-the-loop. The system never auto-rejects "
                    "on demographic proxies. See the project docs for ethics, privacy and fairness.")
    return demo


def launch(server_name: str = "0.0.0.0", server_port: int = 7860):
    demo = build_demo()
    demo.queue(max_size=32).launch(server_name=server_name, server_port=server_port)


__all__ = ["build_demo", "launch"]

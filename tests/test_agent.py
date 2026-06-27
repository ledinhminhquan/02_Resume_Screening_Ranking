"""End-to-end agent tests that run CPU-only with NO heavy ML deps.

The agent is constructed with all model loading disabled, so it uses the
heuristic classifier + gazetteer skills + lexical matcher fallbacks. This proves
the graceful-degradation contract: the full pipeline runs on a clean machine.
"""
import pytest

from resume_screener.config import AppConfig
from resume_screener.agent.screening_agent import ScreeningAgent
from resume_screener.agent.state import Action
from resume_screener.data.samples import SAMPLE_JD, SAMPLE_RESUMES


@pytest.fixture(scope="module")
def agent():
    cfg = AppConfig()
    cfg.serving.log_predictions = False  # don't write logs during tests
    return ScreeningAgent(cfg, load_transformer=False, load_ranker=False, load_skills_model=False)


def test_screen_returns_valid_state(agent):
    state = agent.screen(text=SAMPLE_RESUMES["strong_match.txt"], filename="strong.txt",
                         jd_text=SAMPLE_JD, resume_id="strong")
    d = state.to_dict()
    assert d["action"] in {a.value for a in Action}
    assert d["resume_id"] == "strong"
    assert d["skills"], "gazetteer should find skills"
    assert d["trace"], "tool trace should be populated"
    assert "parser" in d["model_versions"]


def test_unreadable_resume_triggers_clarify(agent):
    state = agent.screen(text="hi", filename="x.txt", jd_text=SAMPLE_JD)
    assert state.action == Action.CLARIFY
    assert state.clarifying_questions


def test_strong_match_scores_higher_than_weak(agent):
    strong = agent.screen(text=SAMPLE_RESUMES["strong_match.txt"], jd_text=SAMPLE_JD, resume_id="s")
    weak = agent.screen(text=SAMPLE_RESUMES["weak_match.txt"], jd_text=SAMPLE_JD, resume_id="w")
    # The strong (ML) resume should match the ML JD better than the marketing one.
    assert strong.match_score >= weak.match_score


def test_rank_orders_candidates(agent):
    resumes = [{"id": k, "text": v} for k, v in SAMPLE_RESUMES.items()]
    result = agent.rank(SAMPLE_JD, resumes, top_k=3)
    assert "ranking" in result and len(result["ranking"]) >= 1
    ranks = [r["rank"] for r in result["ranking"]]
    assert ranks == sorted(ranks)

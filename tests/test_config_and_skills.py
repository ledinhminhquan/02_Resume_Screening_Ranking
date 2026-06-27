import tempfile
from pathlib import Path

from resume_screener.config import AppConfig, load_config, save_config
from resume_screener.models.skill_extractor import extract_skills, SkillExtractor


def test_default_config():
    cfg = AppConfig()
    assert cfg.classifier.model_name.startswith("answerdotai/ModernBERT")
    assert cfg.data.classification_dataset == "opensporks/resumes"
    assert cfg.agent.orchestrator == "rule"


def test_config_roundtrip(tmp_path):
    cfg = AppConfig()
    p = tmp_path / "cfg.yaml"
    save_config(cfg, p)
    loaded = load_config(p)
    assert loaded.classifier.model_name == cfg.classifier.model_name
    assert loaded.agent.shortlist_threshold == cfg.agent.shortlist_threshold


def test_config_ignores_unknown_keys(tmp_path):
    p = tmp_path / "cfg.yaml"
    p.write_text("classifier:\n  model_name: foo/bar\n  some_unknown_key: 1\n", encoding="utf-8")
    cfg = load_config(p)
    assert cfg.classifier.model_name == "foo/bar"


def test_gazetteer_skill_extraction():
    text = "Experienced in Python, PyTorch, Docker, Kubernetes and AWS. Also React.js."
    skills = extract_skills(text)
    assert "python" in skills
    assert "pytorch" in skills
    assert "react" in skills  # React.js canonicalised
    assert "aws" in skills


def test_skill_extractor_gazetteer_only_no_download():
    se = SkillExtractor(use_neural=False)
    res = se.extract("Strong SQL and data analysis skills, plus Tableau.")
    assert "sql" in res.skills
    assert "tableau" in res.skills

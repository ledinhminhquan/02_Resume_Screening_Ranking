from resume_screener.data.preprocessing import clean_text, normalize_label, dehyphenate


def test_clean_text_collapses_whitespace_and_bullets():
    raw = "Skills:\n\n\n   • Python  •  SQL\t\t\n\n"
    out = clean_text(raw)
    assert "•" not in out
    assert "Python" in out and "SQL" in out
    assert "\n\n\n" not in out


def test_dehyphenate_rejoins_split_words():
    assert dehyphenate("experi-\nence") == "experience"


def test_clean_text_truncates():
    assert len(clean_text("a" * 100, max_chars=10)) == 10


def test_clean_text_handles_none():
    assert clean_text(None) == ""


def test_normalize_label():
    assert normalize_label("information technology") == "INFORMATION-TECHNOLOGY"
    assert normalize_label("  HR ") == "HR"

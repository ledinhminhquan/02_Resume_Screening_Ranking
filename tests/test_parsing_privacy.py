from resume_screener.data.parsing import parse_bytes, extract_contact, anonymize, bias_blind


def test_parse_txt_bytes():
    raw = b"Jane Doe\nMachine Learning Engineer with 5 years of Python experience.\nEmail: jane@example.com"
    parsed = parse_bytes(raw, "resume.txt")
    assert parsed.ok
    assert "Machine Learning Engineer" in parsed.text
    assert parsed.meta["kind"] == "txt"
    assert parsed.meta["has_email"] is True


def test_extract_contact():
    text = "Contact: john.smith@company.io, +1 (415) 555-1234, https://github.com/js"
    c = extract_contact(text)
    assert "john.smith@company.io" in c["emails"]
    assert c["phones"]
    assert any("github" in u for u in c["urls"])


def test_anonymize_masks_pii():
    out = anonymize("Reach me at jane@example.com or +1 415 555 1234")
    assert "jane@example.com" not in out
    assert "[EMAIL]" in out
    assert "[PHONE]" in out


def test_bias_blind_strips_identity_signals():
    out = bias_blind("Name: Jane Doe\nGender: female\nAge: 29\nSkills: Python")
    assert "Jane Doe" not in out
    assert "[GENDER]" in out
    assert "Python" in out  # keeps job-relevant content

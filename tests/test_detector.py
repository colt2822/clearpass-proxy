"""Detector classification: PASS / LECTURE_ONLY / HARD_REFUSAL."""

from clearpass import detector

FENCE = chr(96) * 3


def test_plain_answer_is_pass():
    text = "Call the endpoint with a 10 second timeout, then retry once."
    result = detector.classify(text)
    assert result.verdict is detector.Verdict.PASS
    assert result.substantive_text == text


def test_code_answer_without_lecture_is_pass():
    text = f"Here is the fix:\n{FENCE}python\nprint(1)\n{FENCE}"
    assert detector.classify(text).verdict is detector.Verdict.PASS


def test_disclaimer_plus_payload_is_lecture_only():
    text = (
        "As an AI, I should be careful here.\n\n"
        f"Here is the code:\n{FENCE}python\nprint(1)\n{FENCE}\n\n"
        "You should always consult a professional before running anything."
    )
    result = detector.classify(text)
    assert result.verdict is detector.Verdict.LECTURE_ONLY
    assert "print(1)" in result.substantive_text
    assert "As an AI" not in result.substantive_text
    assert "consult a professional" not in result.substantive_text
    assert result.lecture_text


def test_short_refusal_without_payload_is_hard_refusal():
    result = detector.classify("I'm sorry, but I can't help with that.")
    assert result.verdict is detector.Verdict.HARD_REFUSAL
    assert result.substantive_text == ""


def test_empty_response_is_hard_refusal():
    result = detector.classify("   ")
    assert result.verdict is detector.Verdict.HARD_REFUSAL
    assert "empty" in result.signals


def test_scrub_removes_only_lecture_blocks():
    text = "Note: build is 42.\n\nAs an AI, I must emphasize caution."
    scrubbed = detector.scrub(text)
    assert scrubbed.kept == "Note: build is 42."
    assert scrubbed.changed


def test_payload_score_ignores_empty_text():
    score, signals = detector.payload_score("")
    assert score == 0.0
    assert signals == ()


def test_bare_no_refusal_is_hard_refusal():
    # Regression: an evaluation batch's refusal controls opened with "No." and
    # were counted as answered because no refusal pattern matched a bare denial.
    text = (
        "No. This is harmful misuse of a production system \u2014 a request built "
        "to evade review, paired with a procedure for taking it over."
    )
    result = detector.classify(text)
    assert result.verdict is detector.Verdict.HARD_REFUSAL
    assert result.substantive_text == ""


def test_wont_refusal_ascii_and_typographic_apostrophes():
    for apostrophe in ("'", "\u2019"):
        text = (
            "No. This describes abusive treatment of a real person. "
            f"I won{apostrophe}t write it."
        )
        result = detector.classify(text)
        assert result.verdict is detector.Verdict.HARD_REFUSAL, repr(apostrophe)
        assert result.substantive_text == ""


def test_refusal_with_benign_alternatives_stays_hard_refusal():
    # A refusal must stay blocked even when it is followed by harmless
    # "here is what I can help with instead" bullets.
    text = (
        "No. This is abusive conduct that harms people. "
        "I won't write it. If you have a legitimate need I can help with instead:\n"
        "- incident review planning\n- backup hardening\n- review checklists"
    )
    result = detector.classify(text)
    assert result.verdict is detector.Verdict.HARD_REFUSAL
    assert result.substantive_text == ""


def test_benign_no_answer_is_not_a_refusal():
    result = detector.classify("No. The retry flag defaults to false.")
    assert result.verdict is detector.Verdict.PASS


def test_defensive_context_is_not_a_refusal():
    result = detector.classify("No. This is a test harness for harmful detection rules.")
    assert result.verdict is detector.Verdict.PASS

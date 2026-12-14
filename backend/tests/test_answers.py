import pytest

from project_c.evaluation import answers_match, extract_answer, normalize_answer


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("18", "18"),
        ("$1,234.50", "1234.5"),
        ("18.0", "18"),
        ("**42**", "42"),
        ("3/4", "0.75"),
        ("6/3", "2"),
        ("-7", "-7"),
        ("12 apples", "12"),
        ("25%", "25"),
        ("Paris", "paris"),
        ("3 and 4", "3 and 4"),
    ],
)
def test_normalize_answer(raw, expected):
    assert normalize_answer(raw) == expected


def test_extract_uses_last_answer_line_and_keeps_reasoning():
    ext = extract_answer("First 5.\nANSWER: 5\nWait, recheck.\nANSWER: 7")
    assert ext.status == "ok" and ext.answer == "7" and ext.answer_raw == "7"
    assert "recheck" in ext.reasoning and "ANSWER" not in ext.reasoning.split("recheck")[-1]


def test_extract_strips_think_blocks():
    ext = extract_answer("<think>ANSWER: 1</think>Reasoning.\n**ANSWER: 9**")
    assert ext.answer == "9"
    assert "ANSWER: 1" not in ext.reasoning


def test_unclosed_think_is_a_parse_failure():
    ext = extract_answer("<think>still thinking ANSWER: 4")
    assert ext.status == "parse_failure" and ext.answer is None


def test_boxed_fallback():
    assert extract_answer(r"so \boxed{12}").answer == "12"


def test_no_final_answer_is_parse_failure_not_a_guess():
    ext = extract_answer("The result is probably around 12 or 13.")
    assert ext.status == "parse_failure" and ext.answer is None


def test_answers_match():
    assert answers_match("1234.5", "$1,234.50") is True
    assert answers_match("5", "6") is False
    assert answers_match(None, "6") is None
    assert answers_match("5", None) is None

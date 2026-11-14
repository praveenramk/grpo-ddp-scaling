from eval.grader import SELF_TEST_PAIRS, is_correct, normalize, self_test


def test_self_test_pairs_pass():
    assert self_test() == []
    assert len(SELF_TEST_PAIRS) == 6


def test_normalize():
    assert normalize("  \\$1,234  ") == "1234"
    assert normalize("$5$") == "5"
    assert normalize("18 dollars") == "18"
    assert normalize("3.5 square meters") == "3.5"
    assert normalize("[0, \\infty)") == "[0, \\infty)"   # interval comma kept
    assert normalize("(1, 2)") == "(1, 2)"
    assert normalize("\\frac{1}{2}") == "\\frac{1}{2}"
    assert normalize(None) == ""


def test_wrong_and_empty():
    assert not is_correct("19", "18")
    assert not is_correct("", "18")
    assert not is_correct("18", "")
    assert not is_correct("garbage }{", "18")
    assert is_correct("1,000", "1000")

from train.rewards import extract_xml_answer, format_score, score_texts

GOOD = "<reasoning>\nStep 1: 3 + 4 = 7.\nStep 2: done.\n</reasoning>\n<answer>7</answer>\n"


def test_multiline_reasoning_passes_format():
    assert format_score(GOOD) == 1.0


def test_trailing_text_or_missing_tags_fail_format():
    assert format_score(GOOD + "extra words") == 0.0
    assert format_score("<answer>7</answer>") == 0.0
    assert format_score("<reasoning>x</reasoning>") == 0.0


def test_missing_answer_tag_gets_no_correctness():
    fmt, cor, preds = score_texts(["The answer is 7."], ["7"])
    assert preds == [""] and cor == [0.0] and fmt == [0.0]


def test_correct_and_wrong():
    texts = [GOOD, GOOD.replace("<answer>7", "<answer>8"), "no format <answer>7</answer>"]
    fmt, cor, preds = score_texts(texts, ["7", "7", "7"])
    assert fmt == [1.0, 1.0, 0.0]
    assert cor == [2.0, 0.0, 2.0]   # correctness is independent of format (as in the reference)
    assert preds == ["7", "8", "7"]


def test_extract_takes_last_answer():
    assert extract_xml_answer("<answer>1</answer> then <answer> 2 </answer>") == "2"
    assert extract_xml_answer("<answer>3") == "3"


def test_combine_rewards_format_weight():
    from train.rewards import combine_rewards
    texts = [GOOD, GOOD.replace("<answer>7", "<answer>8"), "no format <answer>7</answer>", "nothing"]
    fmt, cor, _ = score_texts(texts, ["7"] * 4)
    assert combine_rewards(fmt, cor) == [f + c for f, c in zip(fmt, cor)] == [3.0, 1.0, 2.0, 0.0]  # reference
    assert combine_rewards(fmt, cor, 0.0) == [2.0, 0.0, 2.0, 0.0]          # correctness only
    assert combine_rewards(fmt, cor, 0.25) == [2.25, 0.25, 2.0, 0.0]

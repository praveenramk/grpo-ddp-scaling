import json
import os

import pytest

from eval.check_accuracy import gold_in_response, possible_miss, report, untagged_gold
from eval.evaluate import default_out_dir, grade, gsm8k_gold, length_sorted_batches, summarize

GOOD = "<reasoning>3 + 4 = 7</reasoning>\n<answer>7</answer>"


def test_gsm8k_gold():
    assert gsm8k_gold("Natalia sold 48/2 = 24 clips...\n#### 72") == "72"
    assert gsm8k_gold("... #### 1,234") == "1234"
    assert gsm8k_gold("#### -5 ") == "-5"


def test_length_sorted_batches_cover_every_index_once():
    lengths = [5, 50, 7, 30, 1]
    batches = length_sorted_batches(lengths, 2)
    assert batches == [[1, 3], [2, 0], [4]]
    assert sorted(i for b in batches for i in b) == list(range(5))


def test_grade_and_summarize_use_training_reward_functions():
    items = grade([GOOD, "The answer is 7.", GOOD.replace(">7<", ">8<")], ["7", "7", "7"])
    assert [i["correct"] for i in items] == [True, False, False]   # no <answer> -> no credit
    assert [i["format"] for i in items] == [True, False, True]
    s = summarize(items)
    assert s["n"] == 3 and s["accuracy"] == pytest.approx(1 / 3) and s["format_rate"] == pytest.approx(2 / 3)
    assert s["empty_pred_rate"] == pytest.approx(1 / 3)


def test_exact_match_is_stricter_than_the_grader():
    answers = ["72", " 72 ", "72.0", "$72", "72 dollars", "\\frac{144}{2}", "73"]
    texts = [f"<reasoning>r</reasoning><answer>{a}</answer>" for a in answers]
    items = grade(texts + ["72"], ["72"] * (len(answers) + 1))     # last one: no <answer> tag
    assert [i["correct"] for i in items] == [True, True, True, True, True, True, False, False]
    assert [i["exact_match"] for i in items] == [True, True, False, False, False, False, False, False]
    s = summarize(items)
    assert s["accuracy"] == pytest.approx(6 / 8) and s["exact_match_accuracy"] == pytest.approx(2 / 8)


def test_default_out_dir(tmp_path):
    ckpt = tmp_path / "ckpt_final"
    ckpt.mkdir()
    assert default_out_dir(str(ckpt)) == str(ckpt / "eval")
    d = default_out_dir("Qwen/Qwen2.5-0.5B-Instruct", out_root="runs")
    assert d.startswith(os.path.join("runs", "eval_Qwen_Qwen2.5-0.5B-Instruct_"))


def test_check_accuracy_report(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "config.json").write_text(json.dumps({"data_source": "x.parquet", "n_problems": 10}))
    samples = [{"step": 0, "gold": "72", "pred": "", "format": 0.0, "correct": False,
                "response": "so the answer is 72 clips"},
               {"step": 1, "gold": "5", "pred": "5", "format": 1.0, "correct": True, "response": GOOD}]
    (run / "samples.jsonl").write_text("\n".join(json.dumps(s) for s in samples))
    m = {"skipped_updates": 0, "scale": 1024.0, "format": 0.5, "correct": 0.25, "zero_adv_frac": 0.5,
         "resp_len_mean": 100.0, "truncated_frac": 0.25}
    (run / "metrics.jsonl").write_text("\n".join(json.dumps(dict(m, step=i)) for i in range(2)))
    assert not possible_miss(samples[0]) and untagged_gold(samples[0]) and not possible_miss(samples[1])
    text = report(str(run))
    assert "possible grading misses: 0" in text and "gold computed but untagged: 1" in text
    assert "-> True" in text and "-> False" not in text          # grader self-test all pass
    assert "so the answer is 72 clips" in text                   # the miss is printed in full


transformers = pytest.importorskip("transformers")


def test_run_eval_greedy_on_tiny_model():
    import torch
    from eval.evaluate import greedy_config, run_eval
    from tests.test_step_cpu import StubTokenizer, tiny_model

    class Tok(StubTokenizer):
        def __call__(self, prompts, return_tensors="pt", padding=True):
            single = isinstance(prompts, str)
            out = super().__call__([prompts] if single else prompts)
            return {k: v[0].tolist() for k, v in out.items()} if single else out

        def apply_chat_template(self, chat, tokenize=False, add_generation_prompt=True):
            return chat[-1]["content"]

    torch.manual_seed(0)
    model, tok = tiny_model(), Tok()
    gen = greedy_config(model, [1], 0, 5)
    assert gen.do_sample is False and gen.repetition_penalty == 1.0 and gen.top_k is None
    problems = [(f"question number {i}" + "x" * i, "1") for i in range(5)]
    items, timing = run_eval(model, tok, problems, batch_size=2, max_new_tokens=5, device=torch.device("cpu"))
    assert [it["idx"] for it in items] == list(range(5))          # original order restored
    assert all(1 <= it["n_tokens"] <= 5 for it in items)
    assert timing["batches"] == 3 and timing["generated_tokens"] == sum(it["n_tokens"] for it in items)
    # greedy decoding is deterministic: a second pass gives the same responses
    again, _ = run_eval(model, tok, problems, batch_size=2, max_new_tokens=5, device=torch.device("cpu"))
    assert [a["response"] for a in again] == [b["response"] for b in items]


def test_gold_matching_ignores_numbers_inside_other_numbers():
    s = lambda resp, pred="x", gold="82": {"gold": gold, "pred": pred, "correct": False, "response": resp}
    assert not gold_in_response(s("the speed is 167.82 mph"))          # Nov 16 false alarm
    assert not gold_in_response(s("about 820 people"))
    assert gold_in_response(s("so 82 apples.")) and gold_in_response(s("total = 82"))
    assert possible_miss(s("I get 82", pred="81"))                       # tagged, wrong, gold present
    assert not possible_miss(s("I get 82", pred=""))                     # untagged: format failure
    assert untagged_gold(s("I get 82", pred=""))

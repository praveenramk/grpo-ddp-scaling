import pandas as pd
import torch
from torch.utils.data import DataLoader

from data.dataset import (EXAMPLE_ANSWER, SYSTEM_PROMPT, TASK_SPECIFIC_INSTRUCTIONS, ProblemDataset,
                          build_prompt, load_rows, make_collate)
from data.prepare import filter_rows, source_stats
from data.samplers import infinite_batches, make_sampler


def test_build_prompt_structure():
    msgs = build_prompt("What is 3*3?")
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user"]
    assert msgs[0]["content"] == SYSTEM_PROMPT + "\n" + TASK_SPECIFIC_INSTRUCTIONS
    assert msgs[1]["content"] == "What is 2+2?"
    assert msgs[2]["content"] == EXAMPLE_ANSWER
    assert msgs[3]["content"] == "What is 3*3?"
    assert "<reasoning>" in SYSTEM_PROMPT and "no units" in TASK_SPECIFIC_INSTRUCTIONS


class FakeTokenizer:
    def apply_chat_template(self, chat, tokenize, add_generation_prompt):
        assert tokenize is False and add_generation_prompt is True
        return "|".join(m["content"] for m in chat) + "|<gen>"


def test_collate():
    prompts, answers, t_collate = make_collate(FakeTokenizer())([("q1", "1"), ("q2", "2")])
    assert answers == ["1", "2"] and 0.0 <= t_collate < 1.0
    assert prompts[0].endswith("q1|<gen>") and prompts[1].endswith("q2|<gen>")


def test_load_rows_from_parquet(tmp_path):
    p = tmp_path / "x.parquet"
    pd.DataFrame({"problem": ["short", "x" * 50], "expected_answer": [3.5, 4.0]}).to_parquet(p)
    rows, source = load_rows(str(p), stream_fallback_n=10, max_problem_chars=20)
    assert rows == [("short", "3.5")] and source == str(p)


def test_filter_rows():
    df = pd.DataFrame({
        "problem": ["a", "a", "b", "c", "d" * 100, "e", "f"],
        "expected_answer": ["1", "1", "", "3", "4", None, " 6 "],
        "problem_source": ["gsm8k", "gsm8k", "gsm8k", "augmented_math", "augmented_gsm8k", "gsm8k",
                           "augmented_gsm8k"],
    })
    out = filter_rows(df, "all", max_problem_chars=50)
    assert out["problem"].tolist() == ["a", "c", "f"]
    assert out["expected_answer"].tolist() == ["1", "3", "6"]
    out = filter_rows(df, "gsm8k_level", max_problem_chars=50)
    assert out["problem"].tolist() == ["a", "f"]


def test_source_stats():
    df = pd.DataFrame({"problem_source": ["gsm8k", "gsm8k", "math"], "verifiable": [True, False, True]})
    s = source_stats(df)
    assert s == {"gsm8k": {"count": 2, "verifiable_rate": 0.5}, "math": {"count": 1, "verifiable_rate": 1.0}}


def test_single_gpu_has_no_sampler():
    assert make_sampler(ProblemDataset([("q", "a")]), 1, 0, dist_on=False) is None


def test_distributed_sampler_shards_disjointly():
    ds = ProblemDataset([(f"q{i}", str(i)) for i in range(10)])
    shards = [list(make_sampler(ds, 2, r, dist_on=True)) for r in range(2)]
    assert set(shards[0]).isdisjoint(shards[1]) and len(shards[0]) == len(shards[1]) == 5


def test_infinite_batches_advances_epochs():
    ds = ProblemDataset([(f"q{i}", str(i)) for i in range(4)])
    sampler = make_sampler(ds, 2, 0, dist_on=True)
    loader = DataLoader(ds, batch_size=1, sampler=sampler, collate_fn=lambda b: b, drop_last=True)
    it = infinite_batches(loader, sampler)
    epoch0 = [next(it)[0][0] for _ in range(2)]
    assert sampler.epoch == 0
    epoch1 = [next(it)[0][0] for _ in range(2)]
    assert sampler.epoch == 1
    assert len(epoch0) == len(epoch1) == 2
    torch.manual_seed(0)
    plain = DataLoader(ds, batch_size=2, shuffle=True, collate_fn=lambda b: b, drop_last=True)
    it = infinite_batches(plain)
    assert len([next(it) for _ in range(5)]) == 5   # cycles past one epoch without a sampler

"""Problem dataset, prompt template and collate (ported from reference/grpo_train_v100.py).

The data stage of one training step. The DataLoader's worker processes run the collate, which
applies the chat template and returns prompt strings; tokenization happens later, in the prep phase
of train/step.py on the training process. Measured data wait is ~0% of an iteration, so this stage
is not a bottleneck (docs/BOTTLENECK_ANALYSIS.md C1). Each row is (problem, expected answer); the
same prompt template is used by held-out evaluation (eval/evaluate.py).
"""
from __future__ import annotations

import os
import time

from torch.utils.data import Dataset

SYSTEM_PROMPT = (
    "A conversation between User and Assistant. The user asks a question, and the Assistant solves it.\n"
    "The assistant first thinks about the reasoning process in the mind and then provides the user\n"
    "with the answer. The reasoning process and answer are enclosed within <reasoning> </reasoning> and\n"
    "<answer> </answer> tags, respectively.\n"
    "Example:\n"
    "<reasoning> ... </reasoning>\n"
    "<answer>42</answer>\n"
)
TASK_SPECIFIC_INSTRUCTIONS = (
    "Put only the final answer inside <answer></answer>: a number or a simplified LaTeX "
    "expression such as \\frac{3}{4}, with no units or words."
)
EXAMPLE_QUESTION = "What is 2+2?"
EXAMPLE_ANSWER = "<reasoning>To calculate 2+2, we add the numbers: 2 + 2 = 4.</reasoning>\n<answer>4</answer>"

STREAM_DATASET = "nvidia/OpenMathInstruct-2"
STREAM_SPLIT = "train_1M"


def build_prompt(question: str) -> list[dict]:
    """Chat messages: system prompt, the 2+2 worked example, then the question."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT + "\n" + TASK_SPECIFIC_INSTRUCTIONS},
        {"role": "user", "content": EXAMPLE_QUESTION},
        {"role": "assistant", "content": EXAMPLE_ANSWER},
        {"role": "user", "content": question},
    ]


def _stream_rows(n: int) -> list[tuple[str, str]]:
    """First n distinct problems with a non-empty answer from OMI-2, streamed (fallback, no parquet)."""
    from datasets import load_dataset
    stream = load_dataset(STREAM_DATASET, split=STREAM_SPLIT, streaming=True)
    seen, rows = set(), []
    for r in stream:
        prob, ans = r["problem"], (r["expected_answer"] or "").strip()
        if ans and prob not in seen:
            seen.add(prob)
            rows.append((prob, ans))
        if len(rows) >= n:
            break
    return rows


def load_rows(path: str, stream_fallback_n: int, max_problem_chars: int) -> tuple[list[tuple[str, str]], str]:
    """(problem, answer) rows from the prepared parquet, or streamed from OMI-2 if it is missing."""
    if path and os.path.exists(path):
        import pandas as pd
        df = pd.read_parquet(path, columns=["problem", "expected_answer"])
        rows = list(zip(df["problem"], df["expected_answer"]))
        source = path
    else:
        rows = _stream_rows(stream_fallback_n)
        source = f"streamed {len(rows)} problems from {STREAM_DATASET} {STREAM_SPLIT}"
    rows = [(p, str(a)) for p, a in rows if len(p) <= max_problem_chars]
    return rows, source


class ProblemDataset(Dataset):
    """In-memory list of (problem, answer) rows; `source` records where they came from (config.json)."""

    def __init__(self, rows: list[tuple[str, str]]):
        self.rows = rows

    @classmethod
    def from_path(cls, path: str, stream_fallback_n: int, max_problem_chars: int):
        rows, source = load_rows(path, stream_fallback_n, max_problem_chars)
        ds = cls(rows)
        ds.source = source
        return ds

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.rows[i]


def make_collate(tokenizer):
    """collate(batch of (question, answer)) -> (prompt strings, gold answers, t_collate seconds).

    t_collate is measured inside the DataLoader worker (the torch profiler cannot see workers)."""
    def collate(batch):
        t0 = time.perf_counter()
        prompts, answers = [], []
        for question, answer in batch:
            prompts.append(tokenizer.apply_chat_template(
                build_prompt(question), tokenize=False, add_generation_prompt=True))
            answers.append(answer)
        return prompts, answers, time.perf_counter() - t0
    return collate

"""Format + correctness rewards (ported from reference/grpo_train_v100.py).

Runs in the reward phase of train/step.py, on the CPU, on the decoded responses (special tokens
stripped). Per response: reward = format_weight * [whole response matches FORMAT_RE] + 2.0 * [correct].
format_weight is grpo.format_reward (1.0 in the reference, 0.25 in the strong-scaling study).
Correctness uses eval.grader.is_correct, the same function held-out evaluation uses, so training
reward and reported accuracy cannot disagree on what counts as correct.
"""
from __future__ import annotations

import re

from eval.grader import is_correct

FORMAT_RE = re.compile(r"^\s*<reasoning>.*?</reasoning>\s*<answer>.*?</answer>\s*$", re.DOTALL)
FORMAT_REWARD = 1.0
CORRECT_REWARD = 2.0


def extract_xml_answer(text: str) -> str:
    """Text after the last <answer> tag, up to the next </answer> if there is one (stripped);
    "" when there is no <answer> tag."""
    if "<answer>" not in text:
        return ""  # no tags -> no correctness credit (prevents format-free reward)
    return text.split("<answer>")[-1].split("</answer>")[0].strip()


def format_score(text: str) -> float:
    """FORMAT_REWARD if the whole response is <reasoning>...</reasoning> <answer>...</answer>, else 0."""
    return FORMAT_REWARD if FORMAT_RE.match(text) else 0.0


def correctness_score(pred: str, gold: str) -> float:
    """CORRECT_REWARD if the grader accepts pred for gold, else 0."""
    return CORRECT_REWARD if is_correct(pred, gold) else 0.0


def combine_rewards(fmt: list[float], cor: list[float], format_weight: float = 1.0) -> list[float]:
    """Per-response reward = format_weight * [format ok] + correctness score.
    format_weight = 1.0 is the reference reward (fmt + cor); 0 means correctness only."""
    return [format_weight * (f > 0) + c for f, c in zip(fmt, cor)]


def score_texts(texts: list[str], golds: list[str]) -> tuple[list[float], list[float], list[str]]:
    """Return (format scores, correctness scores, extracted predictions), one per text."""
    preds = [extract_xml_answer(t) for t in texts]
    fmt = [format_score(t) for t in texts]
    cor = [correctness_score(p, g) for p, g in zip(preds, golds)]
    return fmt, cor, preds

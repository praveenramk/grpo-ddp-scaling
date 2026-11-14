"""Answer grading with math-verify. Training rewards and evaluation both call `is_correct`."""
from __future__ import annotations

import re

from math_verify import parse, verify

# thousands separators: a comma between a digit and exactly three digits (not "[0, \infty)")
_THOUSANDS_RE = re.compile(r"(?<=\d),(?=\d{3}(?:\D|$))")
# a number followed by plain words, e.g. "18 dollars", "3.5 cm" -> keep the number
_TRAILING_UNITS_RE = re.compile(r"^(-?[\d.,/]+)\s+[A-Za-z][A-Za-z .]*$")


def normalize(ans: str) -> str:
    """Strip dollar signs, thousands commas, trailing unit words and surrounding whitespace."""
    if ans is None:
        return ""
    s = str(ans).strip()
    s = s.replace("\\$", "").replace("$", "").strip()
    s = _THOUSANDS_RE.sub("", s)
    m = _TRAILING_UNITS_RE.match(s)
    if m:
        s = m.group(1)
    return s.strip()


def is_correct(pred: str, gold: str) -> bool:
    """True if math-verify says the normalized prediction equals the normalized gold answer."""
    pred, gold = normalize(pred), normalize(gold)
    if not pred or not gold:
        return False
    try:
        g, p = parse(f"${gold}$"), parse(f"${pred}$")
        return len(g) > 0 and len(p) > 0 and bool(verify(g, p))
    except Exception:
        return False


SELF_TEST_PAIRS = [
    ("18", "18"),
    ("0.5", "\\frac{1}{2}"),
    ("\\frac{11}{3}", "11/3"),
    ("18", "\\$18"),
    ("18", "18 dollars"),
    ("[0,\\infty)", "[0, \\infty)"),
]


def self_test() -> list[tuple[str, str]]:
    """Return the (gold, pred) pairs from SELF_TEST_PAIRS that fail; empty list = all pass."""
    return [(g, p) for g, p in SELF_TEST_PAIRS if not is_correct(p, g)]


if __name__ == "__main__":
    failures = self_test()
    for g, p in SELF_TEST_PAIRS:
        print(f"[{'FAIL' if (g, p) in failures else 'ok'}] gold={g!r} pred={p!r}")
    raise SystemExit(1 if failures else 0)

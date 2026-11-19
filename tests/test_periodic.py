import pytest
import torch

pytest.importorskip("transformers")

from eval.periodic import PeriodicEval, counts_to_result, shard, wilson_interval
from tests._dist import run_world
from tests.test_step_cpu import StubTokenizer, tiny_model
from train.config import load_config
from train.distributed import DistState, setup, teardown

PROBLEMS = [(f"question {i} " + "x" * (i % 5), "1") for i in range(10)]


class Tok(StubTokenizer):
    eos_token = "<eos>"

    def __call__(self, prompts, return_tensors="pt", padding=True):
        single = isinstance(prompts, str)
        out = super().__call__([prompts] if single else prompts)
        return {k: v[0].tolist() for k, v in out.items()} if single else out

    def apply_chat_template(self, chat, tokenize=False, add_generation_prompt=True):
        return chat[-1]["content"]


def test_wilson_interval():
    lo, hi = wilson_interval(30, 200)
    assert lo < 0.15 < hi and lo == pytest.approx(0.107, abs=2e-3) and hi == pytest.approx(0.207, abs=2e-3)
    assert wilson_interval(0, 10)[0] == 0.0 and wilson_interval(10, 10)[1] == 1.0


def test_shard_covers_everything_once():
    parts = [shard(list(range(10)), r, 3) for r in range(3)]
    assert sorted(x for p in parts for x in p) == list(range(10))


def test_counts_to_result():
    r = counts_to_result({"correct": 3, "exact_match": 2, "format": 5, "truncated": 1, "n": 10,
                          "generated_tokens": 100})
    assert r["accuracy"] == 0.3 and r["exact_match"] == 0.2 and r["n"] == 10


def cfg_for_eval():
    return load_config([], ["precision.mode=fp32", "grpo.max_new_tokens=4", "eval.every=2",
                            "eval.n_problems=6", "eval.batch_size=4", "run.max_steps=10"])


def test_due_and_subset():
    cfg = cfg_for_eval()
    pe = PeriodicEval(cfg, DistState(False, 0, 1, 0, torch.device("cpu"), False), Tok(), None, PROBLEMS)
    assert len(pe.subset) == 6 and len(pe.full) == 10
    assert [s for s in range(10) if pe.due(s)] == [1, 3, 5, 7]       # step 9 is the final eval instead
    cfg.eval.every = 0
    assert not PeriodicEval(cfg, None, Tok(), None, PROBLEMS).enabled


def _single():
    torch.manual_seed(0)
    model = tiny_model()
    pe = PeriodicEval(cfg_for_eval(), DistState(False, 0, 1, 0, torch.device("cpu"), False), Tok(), None, PROBLEMS)
    result, _ = pe.run(model, full=True)
    return result


def _sharded_worker(rank, world_size):
    cfg = cfg_for_eval()
    st = setup(cfg)
    torch.manual_seed(0)
    model = tiny_model()
    result, t = PeriodicEval(cfg, st, Tok(), None, PROBLEMS).run(model, full=True)
    teardown(st)
    return {"result": result, "training": model.training}


def test_sharded_eval_matches_single_process(tmp_path):
    single = _single()
    a, b = run_world(_sharded_worker, 2, tmp_path)
    assert a["result"] == b["result"]                    # every rank gets the summed counts
    assert a["result"]["n"] == single["n"] == 10
    assert a["result"]["accuracy"] == single["accuracy"] and a["result"]["format"] == single["format"]
    assert a["training"] is True                         # model put back in train mode

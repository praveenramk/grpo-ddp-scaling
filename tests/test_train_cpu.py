"""train.train.main() end to end on CPU: tiny model, stub tokenizer, tmp parquet, tmp run dir."""
import json

import pandas as pd
import pytest

pytest.importorskip("transformers")

import train.train as train_mod
from tests.test_step_cpu import StubTokenizer, tiny_model


class ChatStubTokenizer(StubTokenizer):
    eos_token = "<eos>"

    def apply_chat_template(self, chat, tokenize=False, add_generation_prompt=True):
        return chat[-1]["content"]


def test_main_writes_all_run_files(tmp_path, monkeypatch):
    import copy
    data = tmp_path / "p.parquet"
    pd.DataFrame({"problem": [f"q{i}" for i in range(8)], "expected_answer": ["1"] * 8}).to_parquet(data)

    def fake_load(cfg, device):
        policy = tiny_model().to(device).train()
        ref = copy.deepcopy(policy).eval()
        for p in ref.parameters():
            p.requires_grad = False
        return ChatStubTokenizer(), policy, ref

    monkeypatch.setattr(train_mod, "load_models", fake_load)
    monkeypatch.delenv("RANK", raising=False)
    train_mod.main(["--set", "precision.mode=fp32", "--set", "grpo.max_new_tokens=6",
                    "--set", "grpo.batch_size=2", "--set", "grpo.ppo_epochs=1", "--set", "run.max_steps=3",
                    "--set", f"data.path={data}", "--set", "data.num_workers=0",
                    "--set", f"run.out_dir={tmp_path / 'runs'}", "--set", "run.run_name=cpu"])
    run = tmp_path / "runs" / "cpu"
    cfg = json.loads((run / "config.json").read_text())
    assert cfg["config"]["run"]["max_steps"] == 3 and cfg["n_problems"] == 8 and cfg["world_size"] == 1
    assert cfg["data_source"] == str(data) and cfg["ddp"] is False
    metrics = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    assert [m["step"] for m in metrics] == [0, 1, 2]
    assert all(m["rollout_imbalance"] == 1.0 and m["scale"] == 1.0 for m in metrics)
    assert len((run / "samples.jsonl").read_text().splitlines()) == 3
    summary = json.loads((run / "summary.json").read_text())
    assert summary["steps"] == 3 and summary["summary_excludes_first_steps"] == 2

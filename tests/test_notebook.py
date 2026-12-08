"""notebooks/grpo_1gpu_pipeline.ipynb runs top to bottom on CPU (tiny model, stub tokenizer, tmp parquet).

Executes every code cell in one namespace, the way a kernel would. After the cell tagged "parameters"
it swaps in tiny settings, so the notebook's calls into train/, data/ and eval/ stay in step with the code.
"""
import json
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("transformers")
matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")

import eval.evaluate as eval_mod
import train.train as train_mod
from tests.test_step_cpu import tiny_model
from tests.test_train_cpu import ChatStubTokenizer

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "grpo_1gpu_pipeline.ipynb"


def code_cells(nb):
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            yield "".join(c["source"]), c.get("metadata", {}).get("tags", [])


@pytest.mark.filterwarnings("ignore:FigureCanvasAgg is non-interactive")
def test_notebook_runs_end_to_end_on_cpu(tmp_path, monkeypatch):
    data = tmp_path / "p.parquet"
    pd.DataFrame({"problem": [f"q{i}" for i in range(8)], "expected_answer": ["1"] * 8}).to_parquet(data)
    monkeypatch.setattr(train_mod, "load_tokenizer", lambda cfg: ChatStubTokenizer())
    monkeypatch.setattr(train_mod, "load_policy", lambda cfg, device: tiny_model().to(device).train())
    monkeypatch.setattr(eval_mod, "load_gsm8k", lambda limit: [(f"test {i}", "1") for i in range(limit)])
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    monkeypatch.chdir(NOTEBOOK.parents[1])

    nb = json.loads(NOTEBOOK.read_text())
    shown = []
    ns = {"display": shown.append, "__name__": "__main__"}
    seen_params = False
    for src, tags in code_cells(nb):
        exec(compile(src, str(NOTEBOOK), "exec"), ns)
        if "parameters" in tags:
            seen_params = True
            ns["OVERRIDES"] = ["grpo.global_batch_size=0", "grpo.batch_size=2", "grpo.max_new_tokens=6",
                               "parallel.micro_batch_seqs=3", f"data.path={data}", "eval.batch_size=4"]
            ns["N_STEPS"], ns["N_EVAL"] = 4, 5
    assert seen_params

    df = ns["df"]
    assert list(df.index) == [0, 1, 2, 3]
    # the hand-written step 0 and grpo_step's steps report the same phases
    for p in ns["PHASES"]:
        assert df[f"t_{p}"].notna().all()
    assert ns["cfg"].parallel.reuse_epoch0_logprobs is False          # baseline pipeline
    assert ns["cfg"].grpo.batch_size == 2 and len(ns["slices"]) == 3   # 8 rows in micro-batches of 3
    assert 0.0 <= ns["acc_before"] <= 1.0 and 0.0 <= ns["acc_after"] <= 1.0
    assert shown                                                       # the tables were displayed

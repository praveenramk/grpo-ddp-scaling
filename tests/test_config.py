import dataclasses
import json
import os

import pytest

from train.config import (BASE_CONFIG, REPO_ROOT, Config, add_config_args, config_from_args,
                          from_dict, load_config, per_gpu_batch, to_dict)

CFG_DIR = os.path.join(REPO_ROOT, "configs")


def test_base_yaml_equals_dataclass_defaults():
    assert to_dict(load_config()) == to_dict(Config())


def test_base_yaml_sets_every_field():
    import yaml
    with open(BASE_CONFIG) as f:
        y = yaml.safe_load(f)
    for sec in dataclasses.fields(Config):
        section = getattr(Config(), sec.name)
        assert set(y[sec.name]) == {f.name for f in dataclasses.fields(section)}, sec.name


@pytest.mark.parametrize("name", ["single_gpu.yaml", "ddp_2gpu.yaml", "ddp_4gpu.yaml",
                                  "experiments/baseline_g12.yaml"])
def test_shipped_configs_load(name):
    load_config([os.path.join(CFG_DIR, name)])


def test_overlay_file_and_overrides(tmp_path):
    exp = tmp_path / "exp.yaml"
    exp.write_text("grpo:\n  K: 8\nparallel:\n  comm_hook: fp16\n")
    cfg = load_config([str(exp)], ["grpo.K=2", "run.max_steps=5", "memory.chunked_logprobs=true",
                                   "optim.lr=3e-5", "run.run_name=null", "precision.init_scale=512",
                                   "data.path=foo.parquet"])
    assert cfg.grpo.K == 2                     # --set wins over the file
    assert cfg.parallel.comm_hook == "fp16"    # file overrides base
    assert cfg.grpo.ppo_epochs == 4            # untouched keys keep base values
    assert cfg.run.max_steps == 5 and cfg.memory.chunked_logprobs is True
    assert cfg.optim.lr == 3e-5 and isinstance(cfg.optim.lr, float)
    assert cfg.run.run_name is None
    assert cfg.precision.init_scale == 512.0
    assert cfg.data.path == "foo.parquet"
    cfg = load_config([], ["run.run_name=my_run"])
    assert cfg.run.run_name == "my_run"


@pytest.mark.parametrize("bad", ["grpo.nope=1", "nosection.K=1", "grpo.K=abc", "grpo.K=1.5",
                                 "memory.chunked_logprobs=maybe", "precision.mode=bf16",
                                 "parallel.comm_hook=int8", "grpo.K", "K=4", "grpo.K=null",
                                 "profiling.level=deep", "profiling.profile=true"])
def test_bad_overrides_raise(bad):
    with pytest.raises((KeyError, ValueError)):
        load_config([], [bad])


def test_unknown_key_in_file_raises(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("grpo:\n  KK: 4\n")
    with pytest.raises(KeyError):
        load_config([str(p)])


def test_round_trip_through_json():
    cfg = load_config([], ["grpo.K=6", "run.run_name=x", "precision.mode=fp32"])
    back = from_dict(json.loads(json.dumps(to_dict(cfg))))
    assert back == cfg


def test_cli_parsing():
    cfg = config_from_args(["--config", os.path.join(CFG_DIR, "ddp_2gpu.yaml"),
                            "--set", "grpo.K=4", "--set", "run.max_steps=30"])
    assert cfg.grpo.K == 4 and cfg.run.max_steps == 30


def test_per_gpu_batch_splits_global_batch():
    assert [per_gpu_batch(12, 1, n) for n in (1, 2, 3, 4)] == [12, 6, 4, 3]
    assert per_gpu_batch(0, 5, 4) == 5                      # 0 = off: batch_size is already per GPU
    with pytest.raises(ValueError):
        per_gpu_batch(12, 1, 5)
    with pytest.raises(ValueError):
        per_gpu_batch(8, 1, 3)                              # the old 8-prompt batch cannot split over 3 GPUs


def test_baseline_g12_sets_global_batch():
    cfg = load_config([os.path.join(CFG_DIR, "experiments", "baseline_g12.yaml")])
    assert cfg.grpo.global_batch_size == 12 and cfg.grpo.kl_coef == 0.0
    assert to_dict(load_config())["grpo"]["global_batch_size"] == 0   # base keeps per-GPU batches


def test_optimized_config_differs_from_baseline_only_in_kept_flags():
    """optimized_g12 = baseline_g12 + O1 + O2: what is computed must be identical (strong-scaling showcase)."""
    from train.config import load_config, to_dict
    base = to_dict(load_config([os.path.join(CFG_DIR, "experiments", "baseline_g12.yaml")]))
    opt = to_dict(load_config([os.path.join(CFG_DIR, "experiments", "optimized_g12.yaml")]))
    for sec in base:
        if sec != "parallel":
            assert opt[sec] == base[sec], sec
    diff = {k for k in base["parallel"] if base["parallel"][k] != opt["parallel"][k]}
    assert diff == {"reuse_epoch0_logprobs", "fp16_kv_cache"}
    assert opt["parallel"]["reuse_epoch0_logprobs"] and opt["parallel"]["fp16_kv_cache"]

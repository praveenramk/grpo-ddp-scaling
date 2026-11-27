"""Config system: nested dataclasses loaded from YAML with dot-path CLI overrides.

    cfg = load_config(["configs/ddp_2gpu.yaml"], ["grpo.K=4", "run.max_steps=30"])

`configs/base.yaml` is always loaded first; each extra file overrides only the keys it
sets; `--set a.b=value` overrides are applied last. Unknown keys raise.

Values are type-checked against the dataclass fields (and CHOICES for enumerated strings), so a typo
in a YAML file or a --set fails at startup instead of silently running a different experiment.
train.py writes the resolved config to runs/<run>/config.json. The dataclass defaults equal
configs/base.yaml (the reference algorithm, with batch_size 1 and init_scale 1024).
"""
from __future__ import annotations

import argparse
import dataclasses
import os
import types
import typing
from dataclasses import dataclass, field
from typing import Any, Optional

import yaml

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE_CONFIG = os.path.join(REPO_ROOT, "configs", "base.yaml")


@dataclass
class ModelCfg:
    name: str = "Qwen/Qwen2.5-0.5B-Instruct"


@dataclass
class DataCfg:
    path: str = "data/processed/omi2_gsm8k_level.parquet"
    stream_fallback_n: int = 2000
    max_problem_chars: int = 1500
    num_workers: int = 2         # DataLoader workers (reference default)
    pin_memory: bool = True      # pin tokenized prompts before the host-to-GPU copy


@dataclass
class GrpoCfg:
    """GRPO algorithm settings (defaults = the reference algorithm)."""
    batch_size: int = 1          # prompts per GPU per step
    global_batch_size: int = 0   # prompts per step over all GPUs; > 0 sets batch_size = this / world_size
    K: int = 4                   # rollouts per prompt
    max_new_tokens: int = 256
    ppo_epochs: int = 4
    clip_range: float = 0.2
    kl_coef: float = 0.005
    temperature: float = 1.0
    top_p: float = 0.9
    format_reward: float = 1.0   # weight of the format reward (reference: 1.0; correctness is always 2.0)


@dataclass
class OptimCfg:
    lr: float = 1.0e-5
    min_lr: float = 1.0e-6
    warmup_frac: float = 0.1
    weight_decay: float = 0.1
    max_grad_norm: float = 0.1


@dataclass
class PrecisionCfg:
    mode: str = "fp16"           # fp16 | fp32
    init_scale: float = 1024.0


@dataclass
class MemoryCfg:
    chunked_logprobs: bool = False
    chunk_tokens: int = 128


@dataclass
class ParallelCfg:
    """Parallelism and speed switches. Each optimization flag is off by default and changes how a step
    runs, not what it computes (exact, or equal up to rounding for comm_hook=fp16 and generate_sdpa)."""
    force_ddp: bool = False
    bucket_cap_mb: int = 25
    comm_hook: str = "none"      # none | fp16
    micro_batch_seqs: int = 0
    length_aware: bool = False
    reuse_epoch0_logprobs: bool = False   # O1: no separate old_logprobs pass (train/step.py)
    fp16_kv_cache: bool = False  # O2: generation KV cache in fp16 (exact; train/rollout.py)
    generate_sdpa: str = "default"  # O3: attention kernel during generation: default | math | efficient


@dataclass
class RunCfg:
    max_steps: int = 30
    seed: int = 42
    out_dir: str = "runs"
    run_name: Optional[str] = None
    save_every: int = 0
    save_final: bool = False
    summary_skip: int = 2
    tensorboard: bool = True     # scalars to runs/<run>/tb (rank 0); skipped if tensorboard is missing
    log: str = "all"             # all | essential (metrics.jsonl keeps only the core training/timing keys;
                                 #   summary.json is always complete)
    samples_every: int = 1       # write one sample to samples.jsonl every N steps (0 = never)
    stop_after: int = 0          # > 0: stop after this many steps; the LR schedule still uses max_steps


@dataclass
class EvalCfg:
    every: int = 0               # held-out GSM8K eval every N steps during training (0 = off)
    n_problems: int = 200        # fixed subset: the first N problems of GSM8K test
    batch_size: int = 32
    at_start: bool = True        # also before the first step (only when every > 0)
    final_full: bool = True      # also all 1,319 problems after the last step (only when every > 0)


@dataclass
class ProfilingCfg:
    """level: minimal = only the synchronized t_step (overhead baseline); standard = per-phase
    synchronized timers, per-phase memory and host resources (all timing runs); full = standard plus
    torch.profiler over wait/warmup/active steps (traces only, never for timing)."""
    level: str = "standard"      # minimal | standard | full
    wait: int = 2
    warmup: int = 1
    active: int = 2
    memory_snapshot: bool = False


@dataclass
class Config:
    model: ModelCfg = field(default_factory=ModelCfg)
    data: DataCfg = field(default_factory=DataCfg)
    grpo: GrpoCfg = field(default_factory=GrpoCfg)
    optim: OptimCfg = field(default_factory=OptimCfg)
    precision: PrecisionCfg = field(default_factory=PrecisionCfg)
    memory: MemoryCfg = field(default_factory=MemoryCfg)
    parallel: ParallelCfg = field(default_factory=ParallelCfg)
    run: RunCfg = field(default_factory=RunCfg)
    eval: EvalCfg = field(default_factory=EvalCfg)
    profiling: ProfilingCfg = field(default_factory=ProfilingCfg)


def per_gpu_batch(global_batch_size: int, batch_size: int, world_size: int) -> int:
    """Prompts per GPU per step. global_batch_size = 0 keeps batch_size (already per GPU); otherwise
    the global batch is split evenly over the GPUs (strong scaling), or a ValueError is raised."""
    if global_batch_size <= 0:
        return batch_size
    if global_batch_size % world_size:
        raise ValueError(f"grpo.global_batch_size={global_batch_size} does not split evenly over "
                         f"{world_size} GPUs")
    return global_batch_size // world_size


CHOICES = {
    ("precision", "mode"): {"fp16", "fp32"},
    ("parallel", "comm_hook"): {"none", "fp16"},
    ("profiling", "level"): {"minimal", "standard", "full"},
    ("run", "log"): {"all", "essential"},
    ("parallel", "generate_sdpa"): {"default", "math", "efficient"},
}


# --------------------------------------------------------------------------
# Type coercion
# --------------------------------------------------------------------------
def _field_types(cls) -> dict[str, Any]:
    hints = typing.get_type_hints(cls)
    return {f.name: hints[f.name] for f in dataclasses.fields(cls)}


def _coerce(value: Any, tp: Any, where: str) -> Any:
    """Convert a YAML value to the field type tp (bool, int, float, str or Optional[...]), or raise."""
    origin = typing.get_origin(tp)
    if origin is typing.Union or origin is types.UnionType:
        args = [a for a in typing.get_args(tp) if a is not type(None)]
        if value is None:
            return None
        return _coerce(value, args[0], where)
    if value is None:
        raise ValueError(f"{where}: null is not allowed (expected {tp.__name__})")
    if tp is bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, str) and value.lower() in ("true", "false"):
            return value.lower() == "true"
        raise ValueError(f"{where}: expected bool, got {value!r}")
    if tp is int:
        if isinstance(value, bool):
            raise ValueError(f"{where}: expected int, got {value!r}")
        if isinstance(value, float) and value.is_integer():
            return int(value)
        if isinstance(value, int):
            return value
        raise ValueError(f"{where}: expected int, got {value!r}")
    if tp is float:
        if isinstance(value, bool):
            raise ValueError(f"{where}: expected float, got {value!r}")
        if isinstance(value, (int, float)):
            return float(value)
        if isinstance(value, str):  # YAML reads "1e-5" (no dot) as a string
            try:
                return float(value)
            except ValueError:
                pass
        raise ValueError(f"{where}: expected float, got {value!r}")
    if tp is str:
        return value if isinstance(value, str) else str(value)
    raise TypeError(f"{where}: unsupported field type {tp}")


# --------------------------------------------------------------------------
# dict <-> Config
# --------------------------------------------------------------------------
def to_dict(cfg: Config) -> dict:
    return dataclasses.asdict(cfg)


def from_dict(d: dict) -> Config:
    cfg = Config()
    _apply_dict(cfg, d, source="dict")
    return cfg


def _apply_dict(cfg: Config, d: dict, source: str) -> None:
    if not isinstance(d, dict):
        raise ValueError(f"{source}: top level must be a mapping")
    sections = {f.name for f in dataclasses.fields(cfg)}
    for sec, vals in d.items():
        if sec not in sections:
            raise KeyError(f"{source}: unknown config section '{sec}'")
        if vals is None:
            continue
        if not isinstance(vals, dict):
            raise ValueError(f"{source}: section '{sec}' must be a mapping")
        for key, val in vals.items():
            _set(cfg, sec, key, val, source)


def _set(cfg: Config, sec: str, key: str, val: Any, source: str) -> None:
    sub = getattr(cfg, sec)
    types_ = _field_types(type(sub))
    if key not in types_:
        raise KeyError(f"{source}: unknown config key '{sec}.{key}'")
    val = _coerce(val, types_[key], f"{source}: {sec}.{key}")
    allowed = CHOICES.get((sec, key))
    if allowed is not None and val not in allowed:
        raise ValueError(f"{source}: {sec}.{key}={val!r} not in {sorted(allowed)}")
    setattr(sub, key, val)


def apply_override(cfg: Config, override: str) -> None:
    """Apply one `section.key=value` override; the value is parsed as YAML."""
    if "=" not in override:
        raise ValueError(f"override '{override}' must look like section.key=value")
    path, raw = override.split("=", 1)
    parts = path.strip().split(".")
    if len(parts) != 2:
        raise ValueError(f"override path '{path}' must be section.key")
    sec, key = parts
    if sec not in {f.name for f in dataclasses.fields(cfg)}:
        raise KeyError(f"--set: unknown config section '{sec}'")
    _set(cfg, sec, key, yaml.safe_load(raw) if raw.strip() else "", f"--set {override}")


def load_config(paths: list[str] | None = None, overrides: list[str] | None = None,
                base: str | None = BASE_CONFIG) -> Config:
    """Defaults <- base YAML <- each file in `paths` (base not applied twice) <- `overrides`."""
    cfg = Config()
    files = ([base] if base else []) + [p for p in (paths or [])
                                        if not base or os.path.abspath(p) != os.path.abspath(base)]
    for p in files:
        with open(p) as f:
            _apply_dict(cfg, yaml.safe_load(f) or {}, source=p)
    for o in overrides or []:
        apply_override(cfg, o)
    return cfg


def add_config_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("--config", action="append", default=[],
                        help="YAML file(s) applied on top of configs/base.yaml, in order")
    parser.add_argument("--set", action="append", default=[], dest="overrides",
                        metavar="SECTION.KEY=VALUE", help="dot-path override (repeatable)")
    return parser


def config_from_args(argv: list[str] | None = None) -> Config:
    args = add_config_args(argparse.ArgumentParser()).parse_args(argv)
    return load_config(args.config, args.overrides)

"""CUDA memory snapshot (profiling.level=full and profiling.memory_snapshot=true).

Records allocator history for the first `steps` steps, then dumps mem_rank{r}.pickle
(open it at https://pytorch.org/memory_viz). No-op on CPU or when not enabled.
"""
from __future__ import annotations

import os

import torch


class MemorySnapshot:
    """Allocator-history recorder: start() before the loop, after_step() each step, stop() at the end."""

    def __init__(self, cfg, run_dir: str, rank: int, device: torch.device, steps: int = 3):
        self.enabled = (cfg.profiling.level == "full" and cfg.profiling.memory_snapshot
                        and device.type == "cuda")
        self.path = os.path.join(run_dir, f"mem_rank{rank}.pickle")
        self.steps, self.done = steps, False

    def start(self) -> None:
        if self.enabled:
            torch.cuda.memory._record_memory_history(max_entries=100000)

    def after_step(self, step: int) -> None:
        if self.enabled and not self.done and step + 1 >= self.steps:
            self.stop()

    def stop(self) -> None:
        if self.enabled and not self.done:
            torch.cuda.memory._dump_snapshot(self.path)
            torch.cuda.memory._record_memory_history(enabled=None)
            self.done = True


# ---- memory breakdown (pure, CPU-testable) ----

GB = 1e9


def _tensor_bytes(t) -> int:
    return t.numel() * t.element_size()


def model_memory_gb(model, optimizer=None, ref_model=None, ddp: bool = False) -> dict:
    """Exact sizes of the long-lived training state, from the tensors themselves.

    weights:      all parameters + buffers of the policy (fp32 master weights here)
    grads:        one gradient per trainable parameter, alive from the first backward of the update
                  until zero_grad(set_to_none=True): part of the update phase's transient memory
    optimizer:    AdamW exp_avg + exp_avg_sq (+ step counters); exact once the first step has run
    reference:    the frozen reference model (absent when kl_coef = 0)
    ddp_buckets:  estimate. DDP keeps flat gradient buckets the size of all trainable gradients
                  (gradient_as_bucket_view is off), allocated when the model is wrapped
    """
    trainable = [p for p in model.parameters() if p.requires_grad]
    out = {
        "weights": (sum(_tensor_bytes(p) for p in model.parameters())
                    + sum(_tensor_bytes(b) for b in model.buffers())) / GB,
        "grads": sum(p.numel() * p.element_size() for p in trainable) / GB,
        "optimizer": 0.0,
        "reference": 0.0,
        "ddp_buckets": 0.0,
    }
    if optimizer is not None:
        out["optimizer"] = sum(_tensor_bytes(v) for st in optimizer.state.values()
                               for v in st.values() if hasattr(v, "numel")) / GB
    if ref_model is not None:
        out["reference"] = (sum(_tensor_bytes(p) for p in ref_model.parameters())
                            + sum(_tensor_bytes(b) for b in ref_model.buffers())) / GB
    if ddp:
        out["ddp_buckets"] = out["grads"]
    out["persistent"] = out["weights"] + out["optimizer"] + out["reference"] + out["ddp_buckets"]
    return out


def transient_estimates_gb(arch: dict, n_params: int, rows: int, micro: int, seq_len: int,
                           fp16: bool = True, chunk: int = 128) -> dict:
    """Back-of-envelope sizes of the short-lived tensors, to explain the per-phase transient memory.
    E = micro x seq_len x vocab logits elements of one micro-batch.

    kv_cache:         generate() keeps keys and values for every row, layer and position:
                      rows x seq_len x layers x 2 x kv_heads x head_dim x (2 B fp16 | 4 B fp32)
    logits_nograd:    old-policy pass (train/logprobs.py::token_logprobs_and_entropy): the lm_head output
                      (E x 2 B under autocast) + an fp32 log_softmax and its exp for `chunk` positions only
    logits_update:    training pass (token_logprobs): the lm_head output + a full fp32 copy + cross_entropy's
                      fp32 log_softmax kept for backward: E x (2 + 4 + 4) B (fp32 mode: E x (4 + 4) B)
    autocast_weights: autocast caches an fp16 copy of the (trainable) weights inside an autocast region:
                      n_params x 2 B, held through all of generate(); in the update, backward keeps them
    """
    act = 2 if fp16 else 4
    kv = rows * seq_len * arch["num_hidden_layers"] * 2 * arch["num_key_value_heads"] * arch["head_dim"] * act
    elems = micro * seq_len * arch["vocab_size"]
    chunk_elems = micro * min(chunk, seq_len) * arch["vocab_size"]
    return {"kv_cache": kv / GB,
            "logits_nograd": (elems * act + 2 * chunk_elems * 4) / GB,
            "logits_update": elems * ((2 + 4 + 4) if fp16 else (4 + 4)) / GB,
            "autocast_weights": (n_params * 2 / GB) if fp16 else 0.0}


def model_arch(config) -> dict:
    """The few model-config numbers transient_estimates_gb needs (Hugging Face config object)."""
    heads = config.num_attention_heads
    return {"vocab_size": config.vocab_size, "num_hidden_layers": config.num_hidden_layers,
            "num_key_value_heads": getattr(config, "num_key_value_heads", heads),
            "head_dim": getattr(config, "head_dim", None) or config.hidden_size // heads,
            "hidden_size": config.hidden_size}

"""Check 1a: does fp16 work on this V100 with this model?

Run (about 5 minutes):
  srun -p gpu-short --gres=gpu:v100-sxm2:1 --time=00:30:00 --mem=32G --pty python fp16_smoke_test.py

Pass: readable sample text, logits and grads finite.
This is only a quick sanity check. The real test is 20 training steps (see notes).
"""
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

NAME = "Qwen/Qwen2.5-0.5B-Instruct"
K, MAX_NEW = 8, 256

print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
tok = AutoTokenizer.from_pretrained(NAME)
model = AutoModelForCausalLM.from_pretrained(NAME, dtype=torch.float32).cuda()

msgs = [{"role": "user", "content": "A store sells pens at $3 each. How much do 17 pens cost? Think step by step."}]
# Newer transformers returns a dict here, so ask for one explicitly and take input_ids
enc = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)
ids = enc["input_ids"].cuda()

# 1) fp16 generation: coherent text, rough rollout throughput
torch.cuda.reset_peak_memory_stats()
torch.cuda.synchronize(); t0 = time.perf_counter()
with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
    out = model.generate(ids, max_new_tokens=MAX_NEW, do_sample=True, top_p=0.9,
                         num_return_sequences=K, pad_token_id=tok.pad_token_id)
torch.cuda.synchronize(); dt = time.perf_counter() - t0
new_tokens = (out[:, ids.shape[1]:] != tok.pad_token_id).sum().item()
print(f"generated {new_tokens} tokens in {dt:.1f}s -> {new_tokens / dt:.0f} tok/s (includes warmup; rough)")
print("sample:", tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)[:300])

# 2) fp16 forward + fp32 logprobs + backward: everything finite?
with torch.autocast("cuda", dtype=torch.float16):
    logits = model(out).logits
logp = torch.log_softmax(logits.float(), dim=-1)
tok_logp = logp[:, :-1].gather(-1, out[:, 1:, None]).squeeze(-1)  # same quantity GRPO uses
(-tok_logp.mean()).backward()

grads_finite = all(torch.isfinite(p.grad).all().item()
                   for p in model.parameters() if p.grad is not None)
print("logits finite:", torch.isfinite(logits).all().item(), "| grads finite:", grads_finite)
print(f"peak memory: {torch.cuda.max_memory_allocated() / 1e9:.1f} GB "
      "(no optimizer states or reference model yet; the training run shows the real peak)")

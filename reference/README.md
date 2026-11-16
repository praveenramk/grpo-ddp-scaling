# reference/

Working single-file scripts from the setup phase. Read-only: port their behavior into the modular repo.

| File | What it is |
|---|---|
| grpo_train_v100.py | **Source of truth** for the GRPO step: fp16 port, masks, rewards, loss, DDP path, phase timers, logs |
| allreduce_bench.py | NCCL all-reduce benchmark, 1 MB to 1 GB |
| two_gpu_check.py, test_two_gpus.sbatch | Proves a job gets 2 GPUs that communicate over NCCL |
| run_20step_test.sbatch | 1-GPU fp16 and fp32 20-step runs |
| run_ddp2_test.sbatch | 2-GPU topology, all-reduce benchmark, 10-step DDP smoke test |
| prep_data.py | Dedupe + verify OpenMathInstruct-2 with a process pool |
| check_dataset.py | Split sizes, quality, tokens, grader parse rate |
| check_accuracy.py | Grading-vs-difficulty diagnosis of a run |
| compare_runs.py | Side-by-side run summaries |
| check_gpu.sh, fp16_smoke_test.py | Hardware and fp16 sanity checks |

If the copy of grpo_train_v100.py on the cluster differs from this one (for example, it prints "micro-batch 4 sequences"), tell Claude Code which version is intended.

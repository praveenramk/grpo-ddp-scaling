| Run | Pipeline | Scaling | GPUs | Step (s) | Speedup | Eff. (%) | vs unopt 1 GPU | Rollout tok/s | All-reduce (% step) | Imbalance | Peak mem (GB) | Async ceiling | GSM8K (%) | 95% CI |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fmt0.25_ep1 | unoptimized | reference | 1 | 11.53 | 1.0 | 100 | 1.0 | 811.0 |  | 1.0 | 18.3 | 1.43 | 48.4 | 45.8-51.1 |
| base_2gpu | unoptimized | strong | 2 | 9.16 | 1.26 | 63 | 1.26 | 851.0 | 0.5 | 1.11 | 19.4 | 1.24 | 46.9 | 44.2-49.6 |
| weak_2gpu | unoptimized | weak | 2 | 12.43 | 1.92 | 96 |  | 1366.0 | 0.4 | 1.06 | 19.3 | 1.41 |  |  |
| opt_1gpu | optimized | reference | 1 | 10.46 | 1.0 | 100 | 1.1 | 921.0 |  | 1.0 | 18.4 | 1.38 | 48.2 | 45.5-50.9 |
| opt_2gpu | optimized | strong | 2 | 8.19 | 1.28 | 64 | 1.41 | 900.0 | 0.6 | 1.1 | 19.4 | 1.21 | 45.8 | 43.1-48.5 |
| opt_weak_2gpu | optimized | weak | 2 | 10.47 | 1.93 | 97 |  | 1604.0 | 0.5 | 1.04 | 19.3 | 1.38 |  |  |

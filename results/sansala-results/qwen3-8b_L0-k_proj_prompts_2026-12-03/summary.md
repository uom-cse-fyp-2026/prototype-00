+ /home/sansala/prototype-00/.venv/bin/python /home/sansala/prototype-00/tools/summarize.py results/qwen3-8b-prompts
# Measured operator results

Backend: `mlir_llvm`; shape: `{'batch': 8, 'input': 4096, 'output': 1024, 'group': 32}`.

Preliminary VM measurements. Quantization quality is operator-level; no model perplexity or energy result is implied.

| Mode | Mean us | Median us | p95 us | SD us | Equivalent GOP/s | Mean error vs W4 | Mean error vs FP32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| fp32 | 58909.00 | 58646.63 | 59241.52 | 2305.74 | 1.139 | 0.030888 | 0 |
| static_bf16 | 530017.33 | 527401.44 | 544402.12 | 9409.67 | 0.127 | 8.791e-07 | 0.030916 |
| static_a8 | 104006.72 | 103229.81 | 105555.02 | 4812.30 | 0.645 | 0.17323 | 0.17651 |
| adaptive | 530515.97 | 527884.74 | 546793.86 | 9067.97 | 0.126 | 8.791e-07 | 0.030916 |
| guard_disabled | 104467.29 | 103889.99 | 105960.03 | 4149.73 | 0.642 | 0.17323 | 0.17651 |

| Mode | Prep us | Kernel us | Inspector us | Validity/cache us | Decision us | Dispatch residual us | Cache hits/misses | Fallbacks | A8 selections |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fp32 | 0.00 | n/a | 0.00 | 0.00 | 0.00 | 0.00 | 0/0 | 0 | 0 |
| static_bf16 | 354.71 | 529650.35 | 0.00 | 0.00 | 0.00 | 12.28 | 0/0 | 0 | 0 |
| static_a8 | 810.91 | 103185.38 | 0.00 | 0.00 | 0.00 | 10.43 | 0/0 | 0 | 972 |
| adaptive | 332.76 | 529493.07 | 671.07 | 1.79 | 0.91 | 11.85 | 698/274 | 972 | 0 |
| guard_disabled | 793.64 | 102989.89 | 668.96 | 1.65 | 0.45 | 10.40 | 698/274 | 0 | 972 |

Guard errors (unique held-out inputs, independent of performance selection):

- False-safe: 0 / 315 actually unsafe inputs.
- False-fallback: 9 / 9 actually safe inputs.
- Unsafe among accepted: 0 / 0 accepted inputs.

Paired bootstrap 95% interval for static-BF16/adaptive latency ratio: **0.998 to 1.001**. Values below 1 favor static BF16.

Guard counts are per window. The bootstrap uses whole prompts as its resampling unit.

- Calibration used 72 prompts, 216 windows, and 1728 token rows from 4360 processed tokens.
- Evaluation used 108 prompts, 324 windows, and 2592 token rows from 6868 processed tokens.

## Prompt category

| Group | Calibration windows | Evaluation windows | Evaluation prompts | A8 calls | False-safe / unsafe | False-fallback / safe | Mean W4 error | BF16/adaptive speed ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| communication | 24 | 36 | 12 | 0/108 | 0/36 | 0/0 | 8.7945e-07 | 0.998 |
| extended-context | 24 | 36 | 12 | 0/108 | 0/34 | 2/2 | 8.7586e-07 | 0.997 |
| extraction | 24 | 36 | 12 | 0/108 | 0/36 | 0/0 | 8.95e-07 | 0.999 |
| multilingual | 24 | 36 | 12 | 0/108 | 0/32 | 4/4 | 8.9289e-07 | 0.999 |
| planning | 24 | 36 | 12 | 0/108 | 0/36 | 0/0 | 8.762e-07 | 0.999 |
| reasoning | 24 | 36 | 12 | 0/108 | 0/35 | 1/1 | 8.739e-07 | 0.999 |
| science | 24 | 36 | 12 | 0/108 | 0/35 | 1/1 | 8.712e-07 | 1.000 |
| software | 24 | 36 | 12 | 0/108 | 0/35 | 1/1 | 8.7342e-07 | 1.001 |
| writing | 24 | 36 | 12 | 0/108 | 0/36 | 0/0 | 8.7394e-07 | 1.000 |

## Prompt length

| Group | Calibration windows | Evaluation windows | Evaluation prompts | A8 calls | False-safe / unsafe | False-fallback / safe | Mean W4 error | BF16/adaptive speed ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 128+ tokens | 24 | 42 | 14 | 0/126 | 0/40 | 2/2 | 8.7545e-07 | 0.998 |
| 64–127 tokens | 27 | 45 | 15 | 0/135 | 0/43 | 2/2 | 8.6601e-07 | 0.998 |
| under 64 tokens | 165 | 237 | 79 | 0/711 | 0/232 | 5/5 | 8.8223e-07 | 0.999 |

## Activation distribution

| Group | Calibration windows | Evaluation windows | Evaluation prompts | A8 calls | False-safe / unsafe | False-fallback / safe | Mean W4 error | BF16/adaptive speed ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| high-scale | 18 | 23 | 21 | 0/69 | 0/22 | 1/1 | 8.7355e-07 | 0.997 |
| low-scale | 23 | 32 | 26 | 0/96 | 0/32 | 0/0 | 8.7267e-07 | 0.999 |
| mixed-scale | 33 | 48 | 44 | 0/144 | 0/48 | 0/0 | 8.8723e-07 | 0.999 |
| outlier-dominated | 43 | 86 | 72 | 0/258 | 0/86 | 0/0 | 9.0064e-07 | 0.999 |
| typical | 99 | 135 | 90 | 0/405 | 0/127 | 8/8 | 8.6495e-07 | 0.999 |

- Packed weights + FP32 group scales: 2621440 bytes (vector capacity: 2621440 bytes).
- Metadata reservation estimate: 6688 bytes; allocator bookkeeping is covered only by measured RSS.
- Process peak RSS: 722767872 bytes. This includes references, resident variants, caches and benchmark state.

Timing fields are instrumented, non-overlapping components where practical. Dispatch is a residual that includes output validation and activation-buffer destruction. The FP32 reference has only a whole-invocation measurement.

Seeded workloads repeat within the same process. Repeat on separate VM sessions before claiming a stable speedup.


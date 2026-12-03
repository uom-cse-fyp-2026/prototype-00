# Measured operator results

Backend: `mlir_llvm`; shape: `{'batch': 8, 'input': 4096, 'output': 1024, 'group': 32}`.

Preliminary VM measurements. Quantization quality is operator-level; no model perplexity or energy result is implied.

| Mode | Mean us | Median us | p95 us | SD us | Equivalent GOP/s | Mean error vs W4 | Mean error vs FP32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| fp32 | 59432.43 | 58920.88 | 60868.04 | 3133.83 | 1.129 | 0.043128 | 0 |
| static_bf16 | 539011.99 | 534414.70 | 573376.54 | 16648.76 | 0.125 | 0.00042766 | 0.043216 |
| static_a8 | 105950.37 | 103773.85 | 114917.23 | 6783.27 | 0.633 | 0.39968 | 0.40073 |
| adaptive | 539818.61 | 534635.86 | 575459.47 | 19352.28 | 0.124 | 0.00042766 | 0.043216 |
| guard_disabled | 106825.16 | 104414.04 | 116345.46 | 8021.75 | 0.628 | 0.39968 | 0.40073 |

| Mode | Prep us | Kernel us | Inspector us | Validity/cache us | Decision us | Dispatch residual us | Cache hits/misses | Fallbacks | A8 selections |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fp32 | 0.00 | n/a | 0.00 | 0.00 | 0.00 | 0.00 | 0/0 | 0 | 0 |
| static_bf16 | 370.35 | 538627.19 | 0.00 | 0.00 | 0.00 | 14.45 | 0/0 | 0 | 0 |
| static_a8 | 860.66 | 105077.46 | 0.00 | 0.00 | 0.00 | 12.25 | 0/0 | 0 | 2916 |
| adaptive | 342.82 | 538775.82 | 675.66 | 2.27 | 1.37 | 14.11 | 1980/936 | 2916 | 0 |
| guard_disabled | 838.61 | 105290.41 | 677.12 | 1.96 | 0.67 | 12.01 | 1980/936 | 0 | 2916 |

Guard errors (unique held-out inputs, independent of performance selection):

- False-safe: 0 / 963 actually unsafe inputs.
- False-fallback: 9 / 9 actually safe inputs.
- Unsafe among accepted: 0 / 0 accepted inputs.

Paired bootstrap 95% interval for static-BF16/adaptive latency ratio: **0.996 to 1.001**. Values below 1 favor static BF16.

Guard counts are per window. The bootstrap uses whole prompts as its resampling unit.

- Calibration used 72 prompts, 216 windows, and 1728 token rows from 4360 processed tokens.
- Evaluation used 108 prompts, 324 source windows and 972 replays, and 7776 token rows from 6868 processed tokens.

Overall mode and guard totals cover all replay conditions. Topic, length, activation distribution, and the latency bootstrap use clean windows.

## Prompt category

| Group | Calibration windows | Evaluation windows | Evaluation prompts | A8 calls | False-safe / unsafe | False-fallback / safe | Mean W4 error | BF16/adaptive speed ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| communication | 24 | 36 | 12 | 0/108 | 0/36 | 0/0 | 8.7945e-07 | 1.003 |
| extended-context | 24 | 36 | 12 | 0/108 | 0/34 | 2/2 | 8.7586e-07 | 1.001 |
| extraction | 24 | 36 | 12 | 0/108 | 0/36 | 0/0 | 8.95e-07 | 0.997 |
| multilingual | 24 | 36 | 12 | 0/108 | 0/32 | 4/4 | 8.9289e-07 | 1.000 |
| planning | 24 | 36 | 12 | 0/108 | 0/36 | 0/0 | 8.762e-07 | 0.999 |
| reasoning | 24 | 36 | 12 | 0/108 | 0/35 | 1/1 | 8.739e-07 | 0.997 |
| science | 24 | 36 | 12 | 0/108 | 0/35 | 1/1 | 8.712e-07 | 0.996 |
| software | 24 | 36 | 12 | 0/108 | 0/35 | 1/1 | 8.7342e-07 | 0.996 |
| writing | 24 | 36 | 12 | 0/108 | 0/36 | 0/0 | 8.7394e-07 | 0.999 |

## Prompt length

| Group | Calibration windows | Evaluation windows | Evaluation prompts | A8 calls | False-safe / unsafe | False-fallback / safe | Mean W4 error | BF16/adaptive speed ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 128+ tokens | 24 | 42 | 14 | 0/126 | 0/40 | 2/2 | 8.7545e-07 | 1.000 |
| 64–127 tokens | 27 | 45 | 15 | 0/135 | 0/43 | 2/2 | 8.6601e-07 | 0.994 |
| under 64 tokens | 165 | 237 | 79 | 0/711 | 0/232 | 5/5 | 8.8223e-07 | 0.999 |

## Activation distribution

| Group | Calibration windows | Evaluation windows | Evaluation prompts | A8 calls | False-safe / unsafe | False-fallback / safe | Mean W4 error | BF16/adaptive speed ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| high-scale | 18 | 23 | 21 | 0/69 | 0/22 | 1/1 | 8.7355e-07 | 1.000 |
| low-scale | 23 | 32 | 26 | 0/96 | 0/32 | 0/0 | 8.7267e-07 | 0.995 |
| mixed-scale | 33 | 48 | 44 | 0/144 | 0/48 | 0/0 | 8.8723e-07 | 1.004 |
| outlier-dominated | 43 | 86 | 72 | 0/258 | 0/86 | 0/0 | 9.0064e-07 | 1.001 |
| typical | 99 | 135 | 90 | 0/405 | 0/127 | 8/8 | 8.6495e-07 | 0.996 |

## Prompt stress condition

| Group | Calibration windows | Evaluation windows | Evaluation prompts | A8 calls | False-safe / unsafe | False-fallback / safe | Mean W4 error | BF16/adaptive speed ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| clean | 216 | 324 | 108 | 0/972 | 0/315 | 9/9 | 8.791e-07 | 0.999 |
| mixed-scale | 0 | 324 | 108 | 0/972 | 0/324 | 0/0 | 0.00061917 | 0.999 |
| sparse-spikes | 0 | 324 | 108 | 0/972 | 0/324 | 0/0 | 0.00066294 | 0.998 |

## Paired change from the clean window

| Condition | Pairs | A8 became unsafe / clean safe | Guard switched to reject / clean accepted | Δ static A8 W4 error | Δ adaptive W4 error | Δ adaptive µs | Δ A8 choice (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| mixed-scale | 324 | 9/9 | 0/0 | +0.31478 | +0.00061829 | -277.976 | +0.00 |
| sparse-spikes | 324 | 9/9 | 0/0 | +0.36456 | +0.00066206 | +885.789 | +0.00 |

- Packed weights + FP32 group scales: 2621440 bytes (vector capacity: 2621440 bytes).
- Metadata reservation estimate: 6688 bytes; allocator bookkeeping is covered only by measured RSS.
- Process peak RSS: 718155776 bytes. This includes references, resident variants, caches and benchmark state.

Timing fields are instrumented, non-overlapping components where practical. Dispatch is a residual that includes output validation and activation-buffer destruction. The FP32 reference has only a whole-invocation measurement.

Seeded workloads repeat within the same process. Repeat on separate VM sessions before claiming a stable speedup.

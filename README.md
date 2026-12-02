# NeuroMinds Prototype 00

Prototype 00 evaluates adaptive activation quantization for a single CPU linear
projection, `Y = XWᵀ`. The runtime inspects each input and selects one of two
compiled executors. Both use the same packed 4-bit weights (W4).

| Executor | Activation storage | Arithmetic |
| --- | --- | --- |
| W4/A8 | Signed INT8 | INT32 group dot products, followed by FP32 scaling and accumulation |
| W4/BF16 | BF16 | FP32 arithmetic with dequantized W4 weights |

## Architecture

![Compiler preparation and offline calibration produce native kernels and a frozen policy.](docs/figures/compiler-and-calibration.svg)

The torch-mlir frontend imports and checks a bias-free PyTorch projection.
Templates emit the two quantized kernels. The custom MLIR pass validates their
interfaces and emits the risk predicate. LLVM compiles both kernels and the
predicate ahead of time. Offline calibration measures error and latency and saves
the activation scale, risk limits, and timing estimates in a frozen policy.

![The inspector measures the input, looks up a plan, and checks risk, cost, and plan validity before dispatch.](docs/figures/runtime-dispatch.svg)

Each call measures the current activations, looks up a cached plan, and checks
whether A8 meets the calibrated risk and cost criteria. A plan may be reused
after these checks. The executor uses BF16 when A8 is unsuitable. See the
[architecture notes](docs/ARCHITECTURE.md) for the cache, validity checks, and
fallback rules.

## Benchmark results

One Ubuntu 20.04 run on an Intel Xeon E7-4820 v3 used one CPU thread, batch size
1, 512 input features, 256 output features, and weight groups of 32. The policy
was fitted on 64 synthetic inputs. Evaluation used 16 separate synthetic
inputs with 15 timed repetitions per mode. All six automated tests in that run
passed.

| Mode | Mean latency (µs) | Mean relative L2 vs W4 reference |
| --- | ---: | ---: |
| FP32 reference | 475.52 | 9.656% |
| Static W4/BF16 | 2,853.68 | 0.156% |
| Static W4/A8 | 566.50 | 47.824% |
| Adaptive W4/A8 or W4/BF16 | 2,240.31 | 0.305% |
| Adaptive with risk guard disabled | 569.53 | 47.824% |

Adaptive execution reduced mean latency by **21.5%** compared with static
W4/BF16. The FP32 C++ reference was the fastest measured mode. The guard accepted
all four held-out inputs that met the 3% A8 error budget and rejected all twelve
that exceeded it.

The 3% budget uses the same W4 weights with FP32 activations as its reference.
Against the original FP32 projection, the adaptive output had **9.71%** mean
relative L2 error. These measurements cover one synthetic operator workload on
one CPU. Model quality, GPU performance, and energy use are outside this
evaluation.

[Run summary][summary] · [Raw measurements][benchmark] · [Build and test log][log]

## Run on an Ubuntu VM

The VM needs `just`, tmux, Git, curl, tar, bzip2, CA certificates, and system
Python 3.8 or later. See the [setup guide](docs/UBUNTU_20_04.md) for installation
and troubleshooting. Start the one-time toolchain setup from the repository root.

```bash
just setup-bg
just status
```

Setup builds LLVM, MLIR, and torch-mlir from source on the first run. It keeps
dependencies under `.deps/` and `.venv/` in this checkout. Once setup reports
`succeeded` with exit status `0`, launch the experiment.

```bash
just start
```

The experiment builds the prototype, runs tests, calibrates the policy,
demonstrates A8 → BF16 → A8 switching, and benchmarks held-out inputs. Both
commands run in tmux and continue when the SSH session closes.

| Command | Use |
| --- | --- |
| `just status` | Check the latest job and its exit status |
| `just logs` | Follow the job log |
| `just attach` | Reconnect to the tmux session. Press Ctrl+B, then D to detach. |
| `just stop` | Stop the active job and retain its logs |
| `just` | List all recipes |

Managed runs write to `results/jobs/<job-id>/experiment/` by default.
Start with `summary.md` for the report, `benchmark.csv` for individual
measurements, and `policy.nm` for the frozen calibration policy.

## Further reading

- [Numerical formats and error definitions](docs/NUMERICS.md)
- [Mapping to the NeuroMinds research methodology](docs/METHODOLOGY_MAPPING.md)

Keep that PATH entry in `~/.bashrc` for future sessions. See the
[official installer](https://just.systems/man/en/pre-built-binaries.html).

## Results and compiler artifacts

### Run a small model

The model workflow accepts a chain of up to 16 dense Linear layers, each with
optional bias and ReLU, and at most 1,000,000 parameters. It packs the supplied
weights into W4 and calibrates each layer using activations from the upstream
BF16 model. Evaluation uses fresh synthetic inputs and propagates the actual
chosen outputs between layers. The compiler still prepares the existing linear
kernels ahead of time. The C++ runtime composes those kernels into the model.

On the configured Ubuntu VM, try the included two-layer example:

```bash
just build
just model-run --model examples/tiny_mlp.txt --results results/tiny-mlp --repeats 5
just model-infer --results results/tiny-mlp --input-file examples/tiny_mlp_input.txt
```

Choose a fresh results directory per run. Use `--backend scalar` on
`model-run` for a scalar-only build. Inference loads the saved model snapshot
and layer policies, then takes whitespace-separated FP32 input values in
row-major order. The input file must contain exactly batch × first-layer-width
values. It prints output rows on standard output and layer decisions on
standard error. Build changes require calibrating a fresh run.

To supply your own model, use the helper from your model's Python code at the
repository root, after loading its weights:

```python
from tools.export_model import export_sequential

# model is a torch.nn.Sequential of Linear and optional ReLU modules.
export_sequential(model.eval(), "my-model.txt")
```

The text format starts with `NM_MODEL_V1 <layer-count>`. Each layer starts
with `linear <input-width> <output-width> <relu|identity> <bias|no_bias>`,
followed by the FP32 weight matrix in output-row-major order and, if declared,
one bias per output feature.

The results directory contains `model_benchmark.csv` for complete-forward
latency and relative output error against the original FP32 model,
`model_decisions.csv` for each adaptive layer's choice and reason, and
`layer-*/` for the original calibration artifacts and frozen policies.
The 3% calibration budget applies to the individual linear operation against
its W4 reference. Final output error is measured separately. Synthetic
evaluation characterizes this small model on these inputs. Transformer graphs,
tokenization, and task accuracy are outside this workflow.

### Run Qwen3-8B on the Ubuntu VM

The `qwen3-8b` preset downloads a pinned [Qwen3-8B checkpoint][qwen-checkpoint]
into `.deps/huggingface/hub`. The checkpoint is about 16.4 GB. Allow at least
20 GiB of additional disk space for the checkpoint and model dependencies,
plus space for the compiler build on a fresh VM. For full generation, plan
for at least 24 GiB of available RAM at BF16 with a short prompt and output.
The `--dtype float32` option requires roughly twice the weight memory. The
native projection benchmark only loads the selected tensor into memory.

From the repository root, start a detached job after installing the VM
prerequisites listed above. This command also works on a fresh clone.

```bash
just qwen-setup
just status
```

On a fresh clone, the job installs project Python and starts the download
alongside the LLVM/MLIR toolchain setup. It then builds the prototype with
the new toolchain. On an existing checkout with the toolchain ready, it
downloads alongside prototype compilation. A combined job succeeds once
the build and the checkpoint are ready.

The downloader fetches files directly from Hugging Face with five file
workers by default, enough to fetch the five weight shards in parallel when
they are pending. Set `NM_MODEL_DOWNLOAD_WORKERS` to tune file concurrency
independently of compiler jobs. For example:

```bash
JOBS=8 LINK_JOBS=2 NM_MODEL_DOWNLOAD_WORKERS=5 just qwen-setup
```

Use `just logs` to follow progress. Repeating `just qwen-setup` reuses a
completed toolchain and cached files. To retry only the model download after
project Python is ready, use `just background model-fetch qwen3-8b`. The
`--model qwen3-8b` option also works with `just background build` or
`just setup-bg` when running those steps individually.

After the build succeeds, run either command from the repository root.

```bash
just qwen-generate --prompt 'Explain activation quantization in one sentence.' --max-new-tokens 32
just background qwen-bench --layer 0 --projection k_proj --results results/qwen3-8b-layer0-k
```

`qwen-generate` is the full-model CPU baseline and installs its own pinned CPU
PyTorch and Transformers dependencies on the first run. It then loads the
cached snapshot locally. By default, `qwen-bench` measures one attention
projection with real checkpoint weights and synthetic activations. It writes
`benchmark.csv`, `policy.nm`, and `checkpoint.json`. Use a fresh results
directory for each benchmark.

#### Benchmark with controlled synthetic inputs

The synthetic workload has 128 calibration and 256 held-out windows, with
32 calibration and 64 held-out windows in each of four regimes. The regimes
are standard normal inputs, sparse outliers, a higher input scale, and a
mixture of scales. The activation scale also uses 32 separate normal probes.
Both synthetic and text modes default to eight activation rows per window.

```bash
just background qwen-bench --layer 0 --projection k_proj --results results/qwen3-8b-synthetic
```

Use `--calibration-samples` and `--samples` to change the synthetic counts.
Multiples of four keep the regimes balanced. After the job succeeds, run
`just summarize results/qwen3-8b-synthetic` for the per-regime breakdown.

#### Benchmark with text prompts

Use `--prompts` to run the bundled prompt suite through Qwen's BF16 prefill
and capture the inputs at the selected attention projection. The native
benchmark fits its policy on the calibration captures and evaluates the
frozen policy on captures from different prompts.

```bash
just background qwen-bench --prompts --layer 0 --projection k_proj --results results/qwen3-8b-prompts
just status
```

After the job succeeds, run `just summarize results/qwen3-8b-prompts`.

| Split | Distinct prompts | Eight-token windows | Token activation rows |
| --- | ---: | ---: | ---: |
| Calibration | 72 | 216 | 1,728 |
| Held-out evaluation | 108 | 324 | 2,592 |

The [bundled suite](examples/qwen_prompts.jsonl) covers nine categories and
contains 180 prompts ranging from 30 to 210 Qwen tokens. Each category contains
eight calibration and twelve held-out prompts. Every prompt provides three
non-overlapping windows. The experiment shuffles prompt order using `--seed`
while preserving the splits.
On Qwen3-8B, each token row contains 4,096 values at the default key
projection, so the default operator call uses an
`8 × 4096` activation matrix. `checkpoint.json` records the prompt IDs, token
lengths, window positions, and hashes. The latency interval resamples whole
prompts, while the guard metrics count windows.

The summary groups results by prompt category, token length, and measured
activation distribution. The distribution labels use calibration-only
percentiles. Windows with a peak-to-RMS ratio above P80 are outlier-dominated.
Next, windows with unusually uneven token-row RMS are mixed-scale. Their
score is `(P90 - P10) / (P90 + P10)` across token rows, compared against the
calibration P80 for that score. For the remaining windows, RMS above P80 is
high-scale, RMS below P20 is low-scale, and other windows are typical. The
summary reports coverage, A8 selections, guard errors, W4-relative error,
and latency by group.
Windows from the same prompt can fall in different activation groups.
The labels describe the workload and never enter the runtime dispatch policy.

For a larger or domain-specific workload, pass `--prompts path/to/prompts.jsonl`.
Each JSONL record takes `id`, `split` (`calibration` or `evaluation`), `category`,
and `text`. `--batch` controls tokens per window, `--windows-per-prompt` controls
the number of windows taken, and `--max-prompt-tokens` controls truncation. Each
prompt must still contain at least `batch × windows-per-prompt` tokens after
truncation. The benchmark measures projection error and dispatch on prefill
activations.

#### Replay paired prompt stress cases

```bash
just background qwen-bench --prompts --prompt-stress --layer 0 --projection k_proj \
  --results results/qwen3-8b-paired-stress
```

The policy is fitted on the 216 clean calibration windows. For each of the
324 held-out source windows, the experiment replays the clean activation,
a sparse-spike variant, and a mixed-scale variant with that same frozen policy.
The default suite produces **972 held-out replays** from **108 held-out prompts**.

- Sparse spikes raise about 0.5% of entries to at least 40 times the clean
  window RMS, preserving their signs.
- Mixed scales multiply two of the default eight token rows by 6 and the
  other six by 0.5. Selected entries and rows are seeded and reproducible.

After the job succeeds, run `just summarize results/qwen3-8b-paired-stress`.
The summary shows each condition and paired changes from the same clean
window, including A8 safety transitions, guard decisions, error, and latency.
Natural distribution, topic, and length tables use the clean windows.

Default managed runs save their console log and actual exit code in
`results/jobs/<job-id>/`. Full experiments put measurements in its `experiment/`
subdirectory: raw calibration/benchmark CSVs, frozen policy, guard metrics,
environment and compiler provenance, and `summary.md` / `summary.json`.
Foreground `just all` uses a timestamped results directory. Results are ignored
by Git; no fabricated measurements are committed.

The full build retains `linear.torch.mlir`, `linear.linalg.mlir`, `frontend.json`,
`nm_config.hpp`, `executors.mlir`, `executors.prepared.mlir`,
`executors.llvm.mlir`, optimized LLVM IR and the native object under
`build/generated/`. Exact resolved host packages and Python versions are
retained and copied into successful experiment provenance.

The frontend recognizes only the specified bias-free projection. Quantized
loops are emitted from a restricted template after that contract is checked.
The real preparation pass validates the executor ABI and emits the risk guard;
it does not transform arbitrary Torch/Linalg graphs or generate descriptor
reductions. This is ahead-of-time preparation, not adaptive JIT compilation.

## Research interpretation

The guard estimates activation quantization risk from calibration-only data.
It never reads the current reference-output error. A8 must also have a measured
total-cost advantage, including inspection/decision overhead, before selection.
The adaptive policy may legitimately retain BF16 for every input. Both kernels
are demonstrated separately in forced mode.

Compare numerical error against both actual W4 storage (activation error) and
original FP32 weights (combined error). BF16 fallback retains W4 weight error.
Cheap statistics do not certify per-input quality, and sampling can miss rare
outliers. Report false-safe and false-fallback rates on held-out inputs.

The native runtime evaluates linear operators and small sequential models. The
Qwen CPU baseline uses Transformers for token generation. The project detects
the NVIDIA GPU for provenance and runs its experiments on CPU.

Details: [Ubuntu setup and disconnect/reconnect](docs/UBUNTU_20_04.md),
[architecture](docs/ARCHITECTURE.md), [numerical semantics](docs/NUMERICS.md),
[methodology mapping](docs/METHODOLOGY_MAPPING.md),
[results status](docs/PROTOTYPE_RESULTS.md), and
[supervisor demonstration](docs/SUPERVISOR_DEMO.md).
[summary]: results/jobs/20261117T173353858666Z-all/experiment/summary.md
[benchmark]: results/jobs/20261117T173353858666Z-all/experiment/benchmark.csv
[log]: results/jobs/20261117T173353858666Z-all/experiment/run.log
[qwen-checkpoint]: https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218

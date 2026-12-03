# Architecture

The unit of adaptation is one contiguous, bias-free CPU projection
`X[M,K] * W[N,K]^T -> Y[M,N]`. Both executors read the same packed W4 weights.

## Compiler preparation and calibration

![Build and calibration stages from PyTorch import through native kernels and a frozen policy.](figures/compiler-and-calibration.svg)

`export_linear.py` exports an example `torch.mm(x, w.t())` via `torch.export`
and torch-mlir FX. The pre-lowering graph must contain exactly the transpose
and matrix-multiplication operations. Torch and Linalg IR, a semantic contract
and the Linalg hash are retained. No general graph matching is claimed.

`generate.py` validates the JSON configuration, rejects unsupported formats,
invalid fallbacks, invalid dimensions and unsafe accumulator bounds, then
produces constants and dynamic-shape MLIR loop templates for that operator.
The generated configuration hash includes the frontend provenance.

`nm-opt --nm-prepare-executors` validates the two numerical function signatures
and variant attributes, annotates approvals/version, and emits `nm_risk_guard`.
The generated predicate takes observed maximum, clipping fraction, calibrated
limits and a policy-enabled flag. MLIR lowers that predicate and the kernels
to LLVM IR; `llc` emits the object linked into the runtime. No unimplemented
variant is represented by a function pointer.

Calibration runs the compiled variants on synthetic inputs. It fits the A8
activation scale and guard thresholds against the W4 reference and records the
measured execution costs. The runtime loads this frozen policy for the matching
shape, backend, and environment. The [archived VM log][vm-log] records the
compiler steps and tests.

## Runtime dispatch

![Runtime inspection, plan lookup, and validation select either the A8 or BF16 executor.](figures/runtime-dispatch.svg)

Each `Executor::adaptive` invocation performs these operations:

1. Inspect the current tensor using full or bounded deterministic sampling.
2. Build a shape/configuration/policy/backend/feature key and check the cache.
3. Recheck the exact observed risk predicate and current cost decision, even
   when the coarse bucket matches a cached entry.
4. Construct or update a typed plan with variant, fallback, activation-policy
   ID, configuration version and a validity checksum.
5. Validate the plan and tensor contract before dispatch.
6. Convert activations to actual BF16 or INT8 storage, execute the native
   kernel, and check the FP32 output for overflow.

No reference output enters those decisions. Reference execution belongs only
to calibration, tests and held-out evaluation.

The cache is bounded FIFO. Configuration/policy changes invalidate incompatible
entries; eviction is deterministic. Hits reuse the plan object but do not
eliminate inspection. Cache and validity costs are separately timed. The
implementation makes no assumption about a multi-token reuse horizon.

The CLI keeps the same deterministic packed weights across calibration and
evaluation and checks the base seed. The runtime API assumes immutable,
weight-stationary execution for a policy; changing weight contents requires
recalibration and a new policy. An Executor instance is used by one thread.
Future weight-profile switching must add explicit weight-identity/version
metadata to that contract.

The plan checksum detects stale/inconsistent internal metadata; it is not a
cryptographic integrity or adversarial-input security mechanism.

## Fallback and rejection

An unsupported/stale plan, mismatched policy, or failed risk guard uses the
compiled W4+BF16 fallback. Lack of measured A8 advantage also chooses BF16,
but is recorded as a performance decision rather than a risk failure.

Malformed buffers, invalid shapes, nonfinite activations and mathematical FP32
output overflow are rejected. Precision fallback cannot repair a malformed
tensor or make an overflowing result finite.

## Cost and timing

Calibration measures complete forced-variant invocations in alternating order.
The performance predicate compares measured A8 cost plus current inspection
and calibrated decision/cache cost with static BF16 cost, using a configured
margin and a p95 check. Shape/backend-specific policies are required.

Instrumentation separates inspection, cache/validity, decision, activation
preparation, numerical kernel and dispatch residual. Preparation includes a
full activation-domain validation scan, weight/shape checks, allocation and
activation conversion. Dispatch residual also contains output validation and
temporary-buffer destruction. Whole-invocation latency is the primary operator
comparison. Clock instrumentation itself has overhead and can dominate tiny
shapes. No pure arithmetic-only latency is claimed for the FP32 reference.

There is no persistent activation buffer to reformat when switching variants.
Both paths pay activation preparation on every invocation and use the same W4
buffer. Plan changes and dispatch are charged to the measured invocation; no
separate zero-cost switching measurement is asserted.

## Future replacement boundaries

An MLIR graph-rewrite pass can replace the restricted template emitter while
retaining the native ABI. An ORC JIT could later supply compatible executors.
A global MDE controller could supply versioned shared hardware-state buckets.
Those mechanisms are separate future work; the current runtime never compiles
new kernels or reads hardware sensors inside an operator.

[vm-log]: ../results/jobs/20261117T173353858666Z-all/experiment/run.log

## Selective inspection

`--inspector hierarchical_selective` enables preflight in the root inspector.
The root checks compiled A8 approval, the policy identity and activation scale,
and the shape, backend and effective sampling mode. For linear operators the
effective mode can be determined from the requested mode and input length.
A compatible policy with a disabled calibrated guard also rejects guarded A8
at preflight. With the inspector ablation enabled, a compatible policy can
continue even if its calibrated guard is disabled.

| Outcome | Child calls | Skipped | Execution |
| --- | ---: | ---: | --- |
| Unsupported policy or disabled calibrated guard | 1 | 3 | Direct W4/BF16 |
| Numerical risk rejection | 3 | 1 | Validated BF16 plan |
| Guarded cost decision | 4 | 0 | Validated BF16 or A8 plan |
| Guard-disabled ablation with compatible policy | 3 | 1 | Validated BF16 or A8 plan |

Child calls count eligibility, descriptor extraction, risk and cost as four
stages. Unified has zero child calls. Eager visits all four stages. The ablation
still checks eligibility and cost. The guarded plan path still recomputes the
descriptor, and an A8 dispatch rechecks risk through the existing final
validation. That final recheck is timed in runtime validity, outside the
inspector-stage count.

A direct BF16 invocation has an executed `variant` and empty `descriptor` and
`plan` fields. It checks the tensor contract and clip, and runs the same kernel
preparation, backend checks and full input, packed-weight and output validation
as a planned invocation. It invalidates old policy entries but performs no
cache lookup or insertion. Its CSV row has `cache_lookup=0`, zero hits and
misses, and zero runtime `inspected_bytes`. The guard accuracy labels and
activation statistics in the projection CSV come from a separate evaluation
scan outside the timed invocation. A child count of one therefore does not
imply that the experiment runner never reads the activation for its reports.

`--profile-inspector` adds root coordination, descriptor, eligibility, risk
and cost timers to the benchmark CSV and model layer decision CSV.
Root coordination is measured as time in the root methods less time attributed
to child stages. These measurements include timer overhead, so use a separate
unprofiled run for latency comparisons. Fine timing columns are empty without
profiling, while child counts, cache usage and rejection codes are still
reported. Unprofiled `inspector_us` is the coarse descriptor path time, and
`decision_us` includes selective preflight when present.

## Shared-policy inspector comparisons

Use `--compare-inspectors` with `bench`, `projection-bench`, `model-run` or
`qwen-bench`. This mode runs unified, hierarchical eager, hierarchical
selective, optimized unified and hierarchical cached in one process. It
rotates their trial order on each held-out sample and repeat. Each arm has its
own executors, plan caches, counters and separate warmup state. The native
`bench` path loads one validated policy. The projection and model workflows
fit once per projection or layer, and Qwen exports the weights and captures
the prompt windows once. The held-out split stays separate from calibration.
The existing policy checksum, source fingerprint and environment checks
apply to every arm.

Model comparison produces end-to-end forwards, per-layer traces, and a
separate fixed-activation replay. The latter feeds every arm the same
upstream BF16 activation at each layer, matching the calibration data flow.
End-to-end model forwards share the original input and policies. Their
downstream tensors can differ when earlier layers choose different variants.
Model-wide error is measured against full FP32 and W4 reference forwards.
Layer-replay error and guard labels refer to individual projections on the
fixed activation, before bias and post-activation.

`unified_optimized` runs the same linear preflight, direct BF16 and risk/cost
short-circuit as `hierarchical_selective`. It uses flat functions and has zero
hierarchical child calls. `unified` retains the original full scan and
independent risk/cost evaluation.

`hierarchical_cached` adds a single eligibility slot owned by each executor.
The immutable root and its operator are shared within an arm. Compiled
capabilities are captured when the root is created. The slot keys the
eligibility result by requested shape/backend, effective sampling, policy ID,
policy shape/backend/sampling, configuration and compiled approvals, clip
and scale. A different key replaces the entry and records an invalidation.
Guard enablement and ablation are checked live after the lookup. Numerical
descriptors, risk and cost are recomputed whenever the current call needs
them. A plan-cache or eligibility-cache hit grants neither tensor validity nor
A8 approval for a different input. Executor destruction releases the slot.
The executor is move-only so caches cannot be copied accidentally.

Projection reports use `comparison.csv` and a shared policy manifest.
Sequential comparisons also write `model_comparison.csv`,
`model_comparison_decisions.csv`, and `model_layer_comparison.csv`.
Run `./nm summarize RESULTS --plot` to produce JSON, CSV and an SVG median/p95
chart. The structured summary reports plan and child cache statistics
separately. Inspector object sizes and cached payload bytes exclude allocator
bookkeeping, and model reports count the shared root once. Plan lookup timing
includes invalidation and lookup; plan writes are timed in the decision path.
Per-stage timers remain opt-in. Guard error rates count distinct held-out
windows or layer inputs. A8 selection and fallback rates count timed calls.

Only calibrated projection layers are exercised on Qwen. Current timing
results are scoped to measured VM sessions, and the live cost rule can change
variant choice near its threshold even with the same policy. Compare
unprofiled latency, profiled stage timings and chosen variants separately.

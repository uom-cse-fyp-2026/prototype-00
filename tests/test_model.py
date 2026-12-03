"""Exercise model loading, calibration, evaluation and inference through the CLI."""

import csv
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile


def run(binary, *args, error=None):
    result = subprocess.run(
        [str(binary), *map(str, args)], check=False, capture_output=True, text=True
    )
    if error is None:
        assert result.returncode == 0, result.stdout + result.stderr
    else:
        assert result.returncode != 0 and error in result.stderr, result.stdout + result.stderr
    return result


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def check_workflow(binary, examples, work, inspector):
    model = examples / "tiny_mlp.txt"
    inputs = examples / "tiny_mlp_input.txt"
    results = work / f"model-run-{inspector}"
    inspector_options = ["--inspector", inspector] if inspector != "unified" else []
    if inspector == "hierarchical_selective":
        inspector_options.append("--profile-inspector")
    run(binary, "model-run", "--backend", "scalar", "--model", model, "--results", results,
        "--samples", 16, "--evaluation-samples", 4, "--repeats", 2, "--warmup", 1, *inspector_options)

    benchmark = read_csv(results / "model_benchmark.csv")
    assert len(benchmark) == 4 * 2 * 4
    assert {row["mode"] for row in benchmark} == {"fp32", "static_bf16", "static_a8", "adaptive"}
    assert {row["inspector_mode"] for row in benchmark} == {inspector}
    assert {row["inspector_profiled"] for row in benchmark} == {str(int(inspector == "hierarchical_selective"))}
    assert all(float(row["error_fp32"]) == 0 for row in benchmark if row["mode"] == "fp32")
    decisions = read_csv(results / "model_decisions.csv")
    assert len(decisions) == 4 * 2 * 2
    if inspector == "hierarchical_selective":
        for call in decisions:
            assert call["inspector_profiled"] == "1"
            assert float(call["root_coordination_us"]) >= 0
            assert int(call["child_invocations"]) + int(call["skipped_child_invocations"]) == 4
    else:
        assert all(call["inspector_profiled"] == "0" and call["descriptor_us"] == "" for call in decisions)
    assert all(call["cache_hit"] == "0" for call in decisions if call["sample"] == call["repeat"] == "0")
    for row in benchmark:
        if row["mode"] == "adaptive":
            calls = [call for call in decisions if (call["sample"], call["repeat"]) ==
                     (row["sample"], row["repeat"])]
            assert {call["layer"] for call in calls} == {"0", "1"}
            assert sum(call["selected"] == "w4_a8" for call in calls) == int(row["a8_layers"])
    for layer in (0, 1):
        assert len(read_csv(results / f"layer-{layer}" / "calibration.csv")) == 16

    result = run(binary, "model-infer", "--results", results, "--input-file", inputs, *inspector_options)
    actual = list(map(float, result.stdout.split()))
    # Hand-computed first layer after ReLU is [2, 3, 0]. The final affine
    # layer then gives [2.5, -6.5], allowing for W4 and chosen activation rounding.
    assert len(actual) == 2 and all(abs(a - b) < 0.25 for a, b in zip(actual, [2.5, -6.5])), actual
    assert "layer 0 w4_" in result.stderr and "layer 1 w4_" in result.stderr
    if inspector == "hierarchical_selective":
        assert "skipped_child_invocations=" in result.stderr
    if inspector == "unified":
        eager = run(binary, "model-infer", "--results", results, "--input-file", inputs,
                    "--inspector", "hierarchical_eager")
        eager_values = list(map(float, eager.stdout.split()))
        assert len(eager_values) == 2 and all(abs(a - b) < 0.25 for a, b in zip(eager_values, [2.5, -6.5]))
    run(binary, "model-infer", "--results", results, "--input-file", inputs,
        "--inspector", "other", error="unknown inspector mode")

    wrong_input = work / "wrong.txt"
    wrong_input.write_text("2 1 0 1 5\n", encoding="ascii")
    run(binary, "model-infer", "--results", results, "--input-file", wrong_input,
        error="unexpected values after complete model input")

    first_policy = results / "layer-0" / "policy.nm"
    original_policy = first_policy.read_bytes()
    first_policy.write_bytes((results / "layer-1" / "policy.nm").read_bytes())
    run(binary, "model-infer", "--results", results, "--input-file", inputs,
        error="saved policy does not match model layer")
    first_policy.write_bytes(original_policy)

    snapshot = results / "model.txt"
    snapshot.write_bytes(snapshot.read_bytes() + b"\n")
    run(binary, "model-infer", "--results", results, "--input-file", inputs,
        error="does not match model snapshot")

    broken_model = work / "broken.txt"
    broken_model.write_text("NM_MODEL_V1 2\nlinear 1 1 identity no_bias\n1\n"
                            "linear 2 1 identity no_bias\n1 1\n", encoding="ascii")
    bad_run = work / "bad-run"
    run(binary, "model-run", "--backend", "scalar", "--model", broken_model,
        "--results", bad_run, error="adjacent model layer dimensions do not match")
    assert not bad_run.exists()


def check_projection_inputs(binary, work):
    weights = work / "weights.f32"
    calibration = work / "calibration.f32"
    evaluation = work / "evaluation.f32"
    # Eight samples per split, two rows per sample, and two values per row.
    weights.write_bytes(struct.pack("<4f", 1, 0, 0, 1))
    calibration.write_bytes(struct.pack("<32f", *([0.5] * 32)))
    evaluation.write_bytes(struct.pack("<32f", *([99.0] * 32)))
    options = ["projection-bench", "--backend", "scalar", "--weights", weights, "--input", 2,
               "--output", 2, "--batch", 2, "--samples", 8, "--evaluation-samples", 8,
               "--repeats", 1, "--warmup", 0, "--calibration-inputs", calibration]
    results = work / "external-projection"
    run(binary, *options, "--evaluation-inputs", evaluation, "--results", results)
    cal = read_csv(results / "calibration.csv")
    held_out = read_csv(results / "benchmark.csv")
    assert len(cal) == 8 and all(float(row["max_abs"]) == 0.5 for row in cal)
    assert len(held_out) == 8 * 5 and all(float(row["max_abs"]) == 99.0 for row in held_out)
    manifest = json.loads((results / "benchmark_manifest.json").read_text(encoding="utf-8"))
    assert manifest["activations"] == "external_float32_le" and manifest["policy"]["clip"] == 0.5
    assert manifest["inspector_mode"] == "unified"
    eager_results = work / "external-projection-eager"
    run(binary, *options, "--evaluation-inputs", evaluation, "--results", eager_results,
        "--inspector", "hierarchical_eager")
    manifest = json.loads((eager_results / "benchmark_manifest.json").read_text(encoding="utf-8"))
    assert manifest["inspector_mode"] == "hierarchical_eager"
    eager_rows = read_csv(eager_results / "benchmark.csv")
    assert len(eager_rows) == len(held_out)
    assert all(row["selected"] == "w4_bf16" and row["fallback"] == "1"
               for row in eager_rows if row["mode"] == "adaptive")
    selective_results = work / "external-projection-selective"
    run(binary, *options, "--evaluation-inputs", evaluation, "--results", selective_results,
        "--inspector", "hierarchical_selective", "--profile-inspector")
    manifest = json.loads((selective_results / "benchmark_manifest.json").read_text(encoding="utf-8"))
    assert manifest["inspector_mode"] == "hierarchical_selective" and manifest["inspector_profiled"]
    adaptive_rows = [row for row in read_csv(selective_results / "benchmark.csv") if row["mode"] == "adaptive"]
    assert len(adaptive_rows) == 8
    for row in adaptive_rows:
        assert row["selected"] == "w4_bf16" and row["fallback"] == "1"
        assert row["inspection_rejection"] == "risk_rejected" and row["descriptor_available"] == "1"
        assert row["child_invocations"] == "3" and row["skipped_child_invocations"] == "1"
        assert float(row["cost_us"]) == 0
    comparison = work / "external-projection-comparison"
    run(binary, *options, "--evaluation-inputs", evaluation, "--results", comparison,
        "--compare-inspectors", "--profile-inspector")
    rows = read_csv(comparison / "comparison.csv")
    manifest = json.loads((comparison / "benchmark_manifest.json").read_text())
    assert len(read_csv(comparison / "calibration.csv")) == 8
    assert {row["policy_id"] for row in rows} == {str(manifest["policy"]["id"])}
    assert len(rows) == 8 * (3 + 2 * len(manifest["inspector_modes"]))
    cached = [row for row in rows if row["mode"] == "adaptive" and row["inspector_mode"] == "hierarchical_cached"]
    assert sum(int(row["child_cache_hit"]) for row in cached) == 7
    assert all(row["selected"] == "w4_bf16" and row["inspection_rejection"] == "risk_rejected" for row in cached)
    run(binary, *options, "--evaluation-inputs", calibration, "--results", work / "same-split",
        error="must be different files")
    evaluation.write_bytes(b"short")
    run(binary, *options, "--evaluation-inputs", evaluation, "--results", work / "short-split",
        error="held-out activations must contain exactly 128 bytes")


def check_native_benchmark(binary, work):
    policy = work / "policy.nm"
    options = ["--backend", "scalar", "--input", 4, "--output", 2, "--group", 2,
               "--policy", policy, "--repeats", 1, "--warmup", 0]
    run(binary, "calibrate", *options, "--samples", 8, "--results", work / "native-calibration")
    for inspector in ("hierarchical_eager", "hierarchical_selective"):
        results = work / f"native-benchmark-{inspector}"
        run(binary, "bench", *options, "--samples", 4, "--results", results, "--inspector", inspector)
        manifest = json.loads((results / "benchmark_manifest.json").read_text(encoding="utf-8"))
        assert manifest["inspector_mode"] == inspector and not manifest["inspector_profiled"]
        assert all(row["descriptor_us"] == "" for row in read_csv(results / "benchmark.csv"))


def check_shared_policy_comparisons(binary, examples, work):
    inspectors = {"unified", "hierarchical_eager", "hierarchical_selective", "unified_optimized", "hierarchical_cached"}
    model_results = work / "model-comparison"
    run(binary, "model-run", "--model", examples / "tiny_mlp.txt", "--backend", "scalar",
        "--samples", 16, "--evaluation-samples", 4, "--repeats", 2, "--warmup", 1,
        "--results", model_results, "--compare-inspectors")
    model = read_csv(model_results / "model_comparison.csv")
    assert {row["inspector_mode"] for row in model if row["mode"] == "adaptive"} == inspectors
    decisions = read_csv(model_results / "model_comparison_decisions.csv")
    ids = (model_results / "model_policies.txt").read_text().splitlines()[1:]
    assert len(decisions) == 4 * 2 * 2 * len(inspectors)
    assert all(row["policy_id"] == ids[int(row["layer"])] for row in decisions)
    assert all(row["cache_hit"] == "0" for row in decisions if row["sample"] == row["repeat"] == "0")

    replay = read_csv(model_results / "model_layer_comparison.csv")
    assert len(replay) == len(decisions)
    assert all(row["policy_id"] == ids[int(row["layer"])] for row in replay)
    identities = {}
    for row in replay:
        key = (row["sample"], row["repeat"], row["layer"], row["selected"])
        errors = row["error_w4"], row["error_fp32"], row["guard_accept"], row["actual_a8_safe"]
        assert identities.setdefault(key, errors) == errors
    summarize = Path(__file__).resolve().parents[1] / "tools" / "summarize.py"
    run(sys.executable, summarize, model_results, "--plot")
    report = json.loads((model_results / "comparison_summary.json").read_text())
    assert set(report["workloads"]) == {"model_forward", "fixed_activation_layers"}
    assert len(report["workloads"]["fixed_activation_layers"]) == len(inspectors)
    assert (model_results / "comparison_latency.svg").is_file()

    policy = work / "policy.nm"
    results = work / "projection-comparison"
    options = ["--backend", "scalar", "--input", 4, "--output", 2, "--group", 2,
               "--policy", policy, "--repeats", 2, "--warmup", 1]
    run(binary, "calibrate", *options, "--samples", 8, "--results", work / "calibration")
    run(binary, "bench", *options, "--samples", 4, "--results", results, "--compare-inspectors")
    rows = read_csv(results / "comparison.csv")
    manifest = json.loads((results / "benchmark_manifest.json").read_text())
    assert manifest["shared_policy_comparison"]
    assert {row["policy_id"] for row in rows} == {str(manifest["policy"]["id"])}
    assert {row["inspector_mode"] for row in rows if row["mode"] == "adaptive"} == inspectors
    assert all(row["cache_hit"] == "0" for row in rows if row["sample"] == row["repeat"] == "0")
    trial_count = 3 + 2 * len(inspectors)
    for sample in range(4):
        for repeat in range(2):
            trial = [row for row in rows if int(row["sample"]) == sample and int(row["repeat"]) == repeat]
            assert [int(row["execution_order"]) for row in trial] == list(range(trial_count))
            assert len({row["seed"] for row in trial}) == 1
    run(sys.executable, summarize, results)
    report = json.loads((results / "comparison_summary.json").read_text())
    cached_report = next(row for row in report["workloads"]["projection"]
                         if row["mode"] == "adaptive" and row["inspector_mode"] == "hierarchical_cached")
    assert cached_report["avoided_eligibility_calls"] == 7
    assert cached_report["guard_observations"] == 4 and cached_report["runtime_invocations"] == 8
    assert cached_report["child_cache_payload_bytes"] > 0
    assert cached_report["p95_us"] >= cached_report["median_us"] > 0

    next(row for row in rows if row["mode"] == "adaptive")["policy_id"] = "123456789"
    with (results / "comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    run(sys.executable, summarize, results, error="identical paired seeds and policy IDs")
    run(binary, "bench", *options, "--compare-inspectors", "--inspector", "unified",
        error="mutually exclusive")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="nm-model-test-") as directory:
        binary, examples = (Path(value).resolve() for value in sys.argv[1:3])
        root = Path(directory)
        for inspector in ("unified", "hierarchical_eager", "hierarchical_selective", "unified_optimized", "hierarchical_cached"):
            work = root / inspector
            work.mkdir()
            check_workflow(binary, examples, work, inspector)
        check_projection_inputs(binary, root)
        check_native_benchmark(binary, root)
        shared = root / "shared"
        shared.mkdir()
        check_shared_policy_comparisons(binary, examples, shared)
    print("Model workflow passed")

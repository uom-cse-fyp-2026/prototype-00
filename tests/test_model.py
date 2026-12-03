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
    run(binary, "model-run", "--backend", "scalar", "--model", model, "--results", results,
        "--samples", 16, "--evaluation-samples", 4, "--repeats", 2, "--warmup", 1, *inspector_options)

    benchmark = read_csv(results / "model_benchmark.csv")
    assert len(benchmark) == 4 * 2 * 4
    assert {row["mode"] for row in benchmark} == {"fp32", "static_bf16", "static_a8", "adaptive"}
    assert {row["inspector_mode"] for row in benchmark} == {inspector}
    assert all(float(row["error_fp32"]) == 0 for row in benchmark if row["mode"] == "fp32")
    decisions = read_csv(results / "model_decisions.csv")
    assert len(decisions) == 4 * 2 * 2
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
    if inspector == "unified":
        eager = run(binary, "model-infer", "--results", results, "--input-file", inputs,
                    "--inspector", "hierarchical_eager")
        eager_values = list(map(float, eager.stdout.split()))
        assert len(eager_values) == 2 and all(abs(a - b) < 0.25 for a, b in zip(eager_values, [2.5, -6.5]))
    run(binary, "model-infer", "--results", results, "--input-file", inputs,
        "--inspector", "other", error="inspector must be unified or hierarchical_eager")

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
    results = work / "native-benchmark-eager"
    run(binary, "bench", *options, "--samples", 4, "--results", results, "--inspector", "hierarchical_eager")
    manifest = json.loads((results / "benchmark_manifest.json").read_text(encoding="utf-8"))
    assert manifest["inspector_mode"] == "hierarchical_eager"


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="nm-model-test-") as directory:
        binary, examples = (Path(value).resolve() for value in sys.argv[1:3])
        root = Path(directory)
        for inspector in ("unified", "hierarchical_eager"):
            work = root / inspector
            work.mkdir()
            check_workflow(binary, examples, work, inspector)
        check_projection_inputs(binary, root)
        check_native_benchmark(binary, root)
    print("Model workflow passed")

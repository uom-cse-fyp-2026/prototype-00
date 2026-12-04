#!/usr/bin/env python3
"""Summarize measured CSV files only. Does not synthesize benchmark observations."""
import argparse
import csv
import json
import math
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path


def percentile(values, q):
    ordered = sorted(values)
    return ordered[max(0, math.ceil(len(ordered) * q) - 1)]


def confidence_interval(pairs):
    if len(pairs) < 2:
        return None
    rng = random.Random(4533)
    draws = []
    for _ in range(2000):
        selected = [pairs[rng.randrange(len(pairs))] for _ in pairs]
        baseline = statistics.mean(item[0] for item in selected)
        adaptive = statistics.mean(item[1] for item in selected)
        draws.append(baseline / adaptive)
    return [percentile(draws, .025), percentile(draws, .975)]


def prompt_length(window):
    tokens = window["processed_prompt_tokens"]
    if tokens < 64:
        return "under 64 tokens"
    if tokens < 128:
        return "64–127 tokens"
    return "128+ tokens"


def compare_groups(labels, calibration_counts, adaptive_rows, baselines, prompt_ids):
    groups = defaultdict(list)
    for sample, label in labels.items():
        if label and sample in adaptive_rows:
            groups[label].append(sample)

    result = {}
    for label in sorted(set(groups).union(label for label in calibration_counts if label)):
        samples = groups[label]
        rows = [row for sample in samples for row in adaptive_rows[sample]]
        flags = [(int(adaptive_rows[sample][0]["actual_a8_safe"]), int(adaptive_rows[sample][0]["guard_accept"]))
                 for sample in samples]
        safe = sum(actual for actual, _ in flags)
        adaptive_mean = statistics.mean(float(row["total_us"]) for row in rows) if rows else None
        static_mean = statistics.mean(statistics.mean(baselines[sample]) for sample in samples) if samples else None
        result[label] = {
            "calibration_windows": calibration_counts.get(label, 0), "evaluation_windows": len(samples),
            "distinct_evaluation_prompts": len({prompt_ids[sample] for sample in samples}) if prompt_ids else None,
            "adaptive_a8_calls": sum(row["selected"] == "w4_a8" for row in rows), "adaptive_calls": len(rows),
            "actual_unsafe": len(samples) - safe, "actual_safe": safe,
            "false_safe": sum(not actual and accepted for actual, accepted in flags),
            "false_fallback": sum(actual and not accepted for actual, accepted in flags),
            "mean_adaptive_error_w4": statistics.mean(float(row["error_w4"]) for row in rows) if rows else None,
            "mean_adaptive_us": adaptive_mean, "mean_static_bf16_us": static_mean,
            "adaptive_speedup_vs_static_bf16": static_mean / adaptive_mean if rows else None,
        }
    return result


def stratify_results(path, manifest, capture, modes, baselines, prompt_ids):
    adaptive = defaultdict(list)
    for row in modes["adaptive"]:
        if row["sample"] in baselines:
            adaptive[row["sample"]].append(row)
    if not adaptive:
        return {}
    first = next(iter(adaptive.values()))[0]
    if "actual_a8_safe" not in first or "guard_accept" not in first:
        return {}  # Older reports may lack per-sample guard labels.

    if capture:
        calibration = capture["splits"]["calibration"]["windows"]
        evaluation = capture["splits"]["evaluation"]["windows"]
        clean = [window for window in evaluation if window.get("condition", "clean") == "clean"]
        dimensions = {"Prompt category": lambda window: window.get("category"),
                      "Prompt length": prompt_length,
                      "Activation distribution": lambda window: window.get("distribution")}
        tables = {}
        for name, label in dimensions.items():
            labels = {str(window["sample"]): label(window) for window in clean}
            table = compare_groups(labels, Counter(map(label, calibration)), adaptive, baselines, prompt_ids)
            if table:
                tables[name] = table
        if capture.get("stress"):
            labels = {str(window["sample"]): window["condition"] for window in evaluation}
            tables["Prompt stress condition"] = compare_groups(
                labels, Counter(clean=len(calibration)), adaptive, baselines, prompt_ids,
            )
        return tables

    if manifest.get("activations") == "external_float32_le" or "regime" not in first:
        return {}
    calibration_counts = Counter()
    calibration_file = path.parent / "calibration.csv"
    if calibration_file.is_file():
        with calibration_file.open(newline="") as stream:
            calibration_counts.update(row["regime"] for row in csv.DictReader(stream))
    labels = {sample: rows[0]["regime"] for sample, rows in adaptive.items()}
    return {"Synthetic distribution": compare_groups(labels, calibration_counts, adaptive, baselines, {})}


def paired_stress_results(capture, modes):
    evaluation = capture["splits"]["evaluation"]["windows"]
    expected = set(capture["stress"]["conditions"])
    groups = defaultdict(dict)
    for window in evaluation:
        pair = groups[window["pair_id"]]
        condition = window["condition"]
        if condition in pair:
            raise ValueError("Duplicate prompt stress condition for one source window")
        pair[condition] = window
    if len(groups) != capture["splits"]["evaluation"]["source_window_count"]:
        raise ValueError("Prompt stress pair count does not match source windows")

    a8, adaptive = defaultdict(list), defaultdict(list)
    for row in modes["static_a8"]:
        a8[row["sample"]].append(row)
    for row in modes["adaptive"]:
        adaptive[row["sample"]].append(row)

    def metrics(window):
        sample = str(window["sample"])
        if not a8[sample] or not adaptive[sample]:
            raise ValueError(f"Missing stress measurements for sample {sample}")
        deployed = adaptive[sample]
        return {"static_a8_error": statistics.mean(float(row["error_w4"]) for row in a8[sample]),
                "adaptive_error": statistics.mean(float(row["error_w4"]) for row in deployed),
                "adaptive_us": statistics.mean(float(row["total_us"]) for row in deployed),
                "a8_share": statistics.mean(row["selected"] == "w4_a8" for row in deployed),
                "safe": bool(int(deployed[0]["actual_a8_safe"])),
                "accepted": bool(int(deployed[0]["guard_accept"]))}

    comparisons = defaultdict(list)
    for conditions in groups.values():
        if conditions.keys() != expected or "clean" not in conditions:
            raise ValueError("Incomplete prompt stress pair")
        source = conditions["clean"]
        clean = metrics(source)
        for condition, window in conditions.items():
            if any(window[key] != source[key] for key in ("prompt_id", "start_token", "end_token")):
                raise ValueError("Prompt stress pair points to different source tokens")
            if condition != "clean":
                comparisons[condition].append((clean, metrics(window)))

    result = {}
    for condition, pairs in comparisons.items():
        result[condition] = {
            "paired_windows": len(pairs),
            "clean_a8_safe": sum(clean["safe"] for clean, _ in pairs),
            "a8_became_unsafe": sum(clean["safe"] and not stress["safe"] for clean, stress in pairs),
            "clean_guard_accepted": sum(clean["accepted"] for clean, _ in pairs),
            "guard_switched_to_reject": sum(clean["accepted"] and not stress["accepted"] for clean, stress in pairs),
        }
        for metric in ("static_a8_error", "adaptive_error", "adaptive_us", "a8_share"):
            result[condition][f"mean_delta_{metric}"] = statistics.mean(stress[metric] - clean[metric] for clean, stress in pairs)
    return result


def summarize(path):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("No measurements in " + str(path))
    manifest = json.loads((path.parent / "benchmark_manifest.json").read_text())
    shape = manifest["shape"]
    operations = 2 * shape["batch"] * shape["input"] * shape["output"]
    modes = defaultdict(list)
    sample_means = defaultdict(lambda: defaultdict(list))
    for row in rows:
        latency = float(row["total_us"])
        if not math.isfinite(latency) or latency <= 0:
            raise ValueError("Invalid measured latency")
        modes[row["mode"]].append(row)
        sample_means[row["mode"]][row["sample"]].append(latency)
    summaries = {}
    for mode, group in modes.items():
        times = [float(row["total_us"]) for row in group]
        entry = {"invocations": len(group), "mean_us": statistics.mean(times), "median_us": statistics.median(times),
                 "p95_us": percentile(times, .95), "stdev_us": statistics.stdev(times) if len(times) > 1 else None,
                 "gops_equivalent": operations / (statistics.mean(times) * 1000),
                 "cache_hits": sum(int(row["cache_hit"]) for row in group),
                 "cache_misses": sum(int(row["cache_miss"]) for row in group),
                 "invalidations": sum(int(row["invalidations"]) for row in group),
                 "fallbacks": sum(int(row["fallback"]) for row in group),
                 "a8_selections": sum(row["selected"] == "w4_a8" for row in group)}
        for metric in ("preparation_us", "kernel_us", "inspector_us", "validity_us", "decision_us", "dispatch_us", "error_w4", "error_fp32"):
            values = [float(row[metric]) for row in group]
            if not all(math.isfinite(value) for value in values):
                raise ValueError("Nonfinite measurement in " + metric)
            entry["mean_" + metric] = statistics.mean(values)
            if metric.startswith("error_"):
                entry["max_" + metric] = max(values)
        entry["max_resident_bytes"] = max(int(row["resident_bytes"]) for row in group)
        entry["max_peak_resident_bytes"] = max(int(row["peak_resident_bytes"]) for row in group)
        summaries[mode] = entry
    checkpoint = path.parent / "checkpoint.json"
    capture = None
    if manifest.get("activations") == "external_float32_le" and checkpoint.is_file():
        capture = json.loads(checkpoint.read_text()).get("prompt_capture")
    prompt_ids = {}
    clean_samples = None
    if capture:
        windows = capture["splits"]["evaluation"]["windows"]
        prompt_ids = {str(window["sample"]): window["prompt_id"] for window in windows}
        if len(prompt_ids) != len(windows) or prompt_ids.keys() != sample_means["static_bf16"].keys() or \
                prompt_ids.keys() != sample_means["adaptive"].keys():
            raise ValueError("Prompt window metadata does not match held-out benchmark samples")
        clean_samples = {str(window["sample"]) for window in windows if window.get("condition", "clean") == "clean"}
    grouped_pairs = defaultdict(list)
    for index, static in sample_means["static_bf16"].items():
        if clean_samples is not None and index not in clean_samples:
            continue
        adaptive = sample_means["adaptive"].get(index)
        if adaptive:
            grouped_pairs[prompt_ids.get(index, index)].append((statistics.mean(static), statistics.mean(adaptive)))
    paired = []
    for pairs in grouped_pairs.values():
        static, adaptive = zip(*pairs)
        paired.append((statistics.mean(static), statistics.mean(adaptive)))
    uncertainty_unit = "held-out input, resampling its paired mean latencies; not independent VM sessions"
    if capture:
        uncertainty_unit = "held-out prompt, resampling its paired mean latencies across windows"
        if capture.get("stress"):
            uncertainty_unit = "held-out prompt, resampling its paired mean latencies across clean windows"
    elif manifest.get("activations") == "external_float32_le":
        uncertainty_unit = "unavailable for external activations without prompt provenance"
        paired = []
    interval = confidence_interval(paired)
    guard = json.loads((path.parent / "guard_metrics.json").read_text())
    result = {"manifest": manifest, "modes": summaries, "guard": guard,
              "adaptive_speedup_vs_static_bf16_paired_bootstrap_95_interval": interval,
              "uncertainty_unit": uncertainty_unit}
    strata = stratify_results(path, manifest, capture, modes, sample_means["static_bf16"], prompt_ids)
    if strata:
        result["strata"] = strata
    if capture:
        result["prompt_coverage"] = {
            split: {key: stats[key] for key in ("prompt_count", "window_count", "source_window_count", "token_rows", "tokens_processed")
                    if key in stats}
            for split, stats in capture["splits"].items()
        }
        if "distribution_cutoffs" in capture:
            result["distribution_cutoffs"] = capture["distribution_cutoffs"]
        if capture.get("stress"):
            result["paired_prompt_stress"] = paired_stress_results(capture, modes)
    (path.parent / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    lines = ["# Measured operator results", "", "Backend: `%s`; shape: `%s`." % (manifest["backend"], shape), "",
             "Preliminary VM measurements. Quantization quality is operator-level; no model perplexity or energy result is implied.", "",
             "| Mode | Mean us | Median us | p95 us | SD us | Equivalent GOP/s | Mean error vs W4 | Mean error vs FP32 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for mode in ("fp32", "static_bf16", "static_a8", "adaptive", "guard_disabled"):
        if mode in summaries:
            s = summaries[mode]
            sd = "%.2f" % s["stdev_us"] if s["stdev_us"] is not None else "n/a"
            lines.append("| %s | %.2f | %.2f | %.2f | %s | %.3f | %.5g | %.5g |" %
                         (mode, s["mean_us"], s["median_us"], s["p95_us"], sd, s["gops_equivalent"], s["mean_error_w4"], s["mean_error_fp32"]))
    lines += ["", "| Mode | Prep us | Kernel us | Inspector us | Validity/cache us | Decision us | Dispatch residual us | Cache hits/misses | Fallbacks | A8 selections |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for mode, s in summaries.items():
        kernel = "n/a" if mode == "fp32" else "%.2f" % s["mean_kernel_us"]
        lines.append("| %s | %.2f | %s | %.2f | %.2f | %.2f | %.2f | %d/%d | %d | %d |" %
                     (mode, s["mean_preparation_us"], kernel, s["mean_inspector_us"], s["mean_validity_us"], s["mean_decision_us"],
                      s["mean_dispatch_us"], s["cache_hits"], s["cache_misses"], s["fallbacks"], s["a8_selections"]))
    lines += ["", "Guard errors (unique held-out inputs, independent of performance selection):", "",
              "- False-safe: %s / %s actually unsafe inputs." % (guard["false_safe"], guard["actual_unsafe"]),
              "- False-fallback: %s / %s actually safe inputs." % (guard["false_fallback"], guard["actual_safe"]),
              "- Unsafe among accepted: %s / %s accepted inputs." % (guard["false_safe"], guard["accepted"]), ""]
    if interval:
        lines += [f"Paired bootstrap 95% interval for static-BF16/adaptive latency ratio: **{interval[0]:.3f} to {interval[1]:.3f}**. Values below 1 favor static BF16.", ""]
    if capture:
        lines += ["Guard counts are per window. The bootstrap uses whole prompts as its resampling unit.", ""]
        for split, stats in result["prompt_coverage"].items():
            source_count = stats.get("source_window_count", stats["window_count"])
            coverage = f"{stats['window_count']} windows"
            if source_count != stats["window_count"]:
                coverage = f"{source_count} source windows and {stats['window_count']} replays"
            lines += [f"- {split.title()} used {stats['prompt_count']} prompts, {coverage}, "
                      f"and {stats['token_rows']} token rows from {stats['tokens_processed']} processed tokens."]
        lines += [""]
        if capture.get("stress"):
            lines += ["Overall mode and guard totals cover all replay conditions. Topic, length, activation distribution, "
                      "and the latency bootstrap use clean windows.", ""]
    for dimension, groups in strata.items():
        lines += [f"## {dimension}", "",
                  "| Group | Calibration windows | Evaluation windows | Evaluation prompts | A8 calls | False-safe / unsafe | False-fallback / safe | Mean W4 error | BF16/adaptive speed ratio |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for label, group in groups.items():
            markdown_label = label.replace("|", "&#124;")
            prompts = group["distinct_evaluation_prompts"]
            error = group["mean_adaptive_error_w4"]
            speedup = group["adaptive_speedup_vs_static_bf16"]
            error_text = f"{error:.5g}" if error is not None else "—"
            speedup_text = f"{speedup:.3f}" if speedup is not None else "—"
            lines.append(f"| {markdown_label} | {group['calibration_windows']} | {group['evaluation_windows']} | "
                         f"{prompts if prompts is not None else '—'} | {group['adaptive_a8_calls']}/{group['adaptive_calls']} | "
                         f"{group['false_safe']}/{group['actual_unsafe']} | {group['false_fallback']}/{group['actual_safe']} | "
                         f"{error_text} | {speedup_text} |")
        lines.append("")
    if "paired_prompt_stress" in result:
        lines += ["## Paired change from the clean window", "",
                  "| Condition | Pairs | A8 became unsafe / clean safe | Guard switched to reject / clean accepted | Δ static A8 W4 error | Δ adaptive W4 error | Δ adaptive µs | Δ A8 choice (pp) |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for condition, effect in sorted(result["paired_prompt_stress"].items()):
            lines.append(f"| {condition} | {effect['paired_windows']} | {effect['a8_became_unsafe']}/{effect['clean_a8_safe']} | "
                         f"{effect['guard_switched_to_reject']}/{effect['clean_guard_accepted']} | "
                         f"{effect['mean_delta_static_a8_error']:+.5g} | {effect['mean_delta_adaptive_error']:+.5g} | "
                         f"{effect['mean_delta_adaptive_us']:+.3f} | {100 * effect['mean_delta_a8_share']:+.2f} |")
        lines.append("")
    memory_row = rows[-1]
    lines += ["- Packed weights + FP32 group scales: %s bytes (vector capacity: %s bytes)." % (memory_row["weight_bytes"], memory_row["weight_capacity_bytes"]),
              "- Metadata reservation estimate: %s bytes; allocator bookkeeping is covered only by measured RSS." % memory_row["metadata_bytes"],
              "- Process peak RSS: %s bytes. This includes references, resident variants, caches and benchmark state." % max(int(r["peak_resident_bytes"]) for r in rows),
              "", "Timing fields are instrumented, non-overlapping components where practical. Dispatch is a residual that includes output validation and activation-buffer destruction. The FP32 reference has only a whole-invocation measurement.",
              "", "Seeded workloads repeat within the same process. Repeat on separate VM sessions before claiming a stable speedup.", ""]
    (path.parent / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    from compare_inspectors import summarize_comparison

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path, nargs="?", default=Path("results"))
    p.add_argument("--plot", action="store_true", help="write an SVG latency plot for inspector comparisons")
    a = p.parse_args()
    comparison_files = ("comparison.csv", "model_comparison.csv")
    filenames = ("benchmark.csv", *comparison_files)
    paths = [a.path] if a.path.is_file() else sorted(path for filename in filenames for path in a.path.rglob(filename))
    if not paths:
        p.error("no benchmark or comparison CSVs found")
    for path in paths:
        if path.name in comparison_files:
            summarize_comparison(path, a.plot)
        else:
            summarize(path)

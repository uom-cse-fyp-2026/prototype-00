"""Summarize a same-process inspector comparison and optionally plot latency."""

from collections import defaultdict
import csv
from html import escape
import json
import math
from pathlib import Path
import statistics


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"No measurements in {path}")
    return rows


def rate(numerator, denominator):
    return numerator / denominator if denominator else None


def numbers(rows, key):
    values = [float(row[key]) for row in rows if row.get(key) not in (None, "")]
    if not all(math.isfinite(value) for value in values):
        raise ValueError(f"Nonfinite measurement in {key}")
    return values


def count(rows, key):
    return sum(int(row.get(key, 0)) for row in rows)


def trial_key(row):
    return row["sample"], row["repeat"], row.get("layer")


def check_pairs(groups, inspectors):
    paired = [(key, rows) for key, rows in groups.items() if key[0] in ("adaptive", "guard_disabled")]
    if {inspector for (mode, inspector), _ in paired if mode == "adaptive"} != set(inspectors):
        raise ValueError("Adaptive arms differ from the comparison manifest")
    reference = None
    for _, rows in paired:
        identity = {trial_key(row): (row["seed"], row.get("policy_id")) for row in rows}
        if len(identity) != len(rows) or (reference is not None and identity != reference):
            raise ValueError("Comparison arms do not contain identical paired seeds and policy IDs")
        reference = identity


def guard_metrics(rows):
    observations = {}
    for row in rows:
        key = row["sample"], row.get("layer")
        label = int(row["actual_a8_safe"]), int(row["guard_accept"])
        if observations.setdefault(key, label) != label:
            raise ValueError("Guard labels changed across repeats of one activation")
    outcomes = observations.values()
    safe = sum(actual for actual, _ in outcomes)
    unsafe = len(observations) - safe
    false_safe = sum(not actual and accepted for actual, accepted in outcomes)
    false_fallback = sum(actual and not accepted for actual, accepted in outcomes)
    selected = [row for row in rows if row.get("selected") == "w4_a8"]
    unsafe_selected = sum(not int(row["actual_a8_safe"]) for row in selected)
    return {"guard_observations": len(observations), "actual_safe": safe, "actual_unsafe": unsafe,
            "false_safe": false_safe, "false_fallback": false_fallback,
            "false_safe_rate_among_unsafe": rate(false_safe, unsafe),
            "false_fallback_rate_among_safe": rate(false_fallback, safe),
            "unsafe_a8_selections": unsafe_selected,
            "unsafe_fraction_among_a8_selections": rate(unsafe_selected, len(selected))}


def summarize_arm(timing, runtime, adaptive):
    times = sorted(numbers(timing, "total_us"))
    if len(times) != len(timing) or times[0] <= 0:
        raise ValueError("Invalid latency in comparison")
    result = {"measurements": len(times), "mean_us": statistics.mean(times),
              "median_us": statistics.median(times), "p95_us": times[math.ceil(.95 * len(times)) - 1]}
    for key in ("error_w4", "error_fp32"):
        values = numbers(timing, key)
        if values:
            result["mean_" + key] = statistics.mean(values)
            result["max_" + key] = max(values)
    if not runtime:
        return result
    for key in ("inspector_us", "plan_lookup_us", "decision_us", "descriptor_us", "root_coordination_us",
                "eligibility_us", "risk_us", "cost_us", "child_cache_lookup_us"):
        values = numbers(runtime, key)
        if values:
            result["mean_" + key] = statistics.mean(values)
    for key in ("cache_hit", "cache_miss", "invalidations", "child_cache_hit", "child_cache_miss",
                "child_cache_invalidated", "child_invocations", "skipped_child_invocations", "fallback"):
        result[key + "_count"] = count(runtime, key)
    total = len(runtime)
    hits, misses = result["cache_hit_count"], result["cache_miss_count"]
    child_hits, child_misses = result["child_cache_hit_count"], result["child_cache_miss_count"]
    a8 = sum(row.get("selected") == "w4_a8" for row in runtime)
    # A model root is shared by its layers. Sum one slot per layer and count the root once.
    slots = defaultdict(int)
    for row in runtime:
        layer = row.get("layer")
        slots[layer] = max(slots[layer], int(row.get("child_cache_bytes", 0)))
    result.update(runtime_invocations=total, a8_selections=a8, a8_selection_rate=rate(a8, total),
                  fallback_rate=rate(result["fallback_count"], total),
                  plan_cache_hit_rate=rate(hits, hits + misses),
                  plan_invalidations_per_invocation=rate(result["invalidations_count"], total),
                  child_cache_hit_rate=rate(child_hits, child_hits + child_misses),
                  child_cache_invalidation_rate=rate(result["child_cache_invalidated_count"], child_hits + child_misses),
                  avoided_eligibility_calls=child_hits,
                  inspector_object_bytes=max(int(row.get("inspector_bytes", 0)) for row in runtime),
                  child_cache_payload_bytes=sum(slots.values()))
    if adaptive:
        result["no_descriptor_calls"] = total - count(runtime, "descriptor_available")
        rejections = defaultdict(int)
        for row in runtime:
            rejections[row["inspection_rejection"]] += 1
        result["inspection_rejections"] = dict(rejections)
    if "actual_a8_safe" in runtime[0] and adaptive:
        result.update(guard_metrics(runtime))
    return result


def report_workload(rows, inspectors, layer_traces=None):
    groups = defaultdict(list)
    runtime_by_arm = defaultdict(list)
    for row in rows:
        groups[row["mode"], row["inspector_mode"]].append(row)
    check_pairs(groups, inspectors)
    for row in layer_traces or []:
        runtime_by_arm[row["inspector_mode"]].append(row)
    unified = {trial_key(row): float(row["total_us"]) for row in groups["adaptive", "unified"]}
    result = []
    for (mode, inspector), group in groups.items():
        adaptive = mode in ("adaptive", "guard_disabled")
        runtime = runtime_by_arm[inspector] if layer_traces is not None else group
        entry = summarize_arm(group, runtime, adaptive)
        if mode == "adaptive":
            entry["mean_paired_delta_vs_unified_us"] = statistics.mean(
                float(row["total_us"]) - unified[trial_key(row)] for row in group)
        result.append({"mode": mode, "inspector_mode": inspector, **entry})
    return result


def write_plot(path, workload, results):
    series = [entry for entry in results if entry["mode"] == "adaptive"]
    scale = 430 / max(entry["p95_us"] for entry in series)
    height = 72 + 53 * len(series)
    lines = [f'<svg xmlns="http://www.w3.org/2000/svg" width="820" height="{height}" '
             f'viewBox="0 0 820 {height}" role="img">',
             f'<title>Adaptive latency comparison, {escape(workload)}</title>',
             f'<rect width="820" height="{height}" fill="white"/>',
             '<g font-family="sans-serif" font-size="13" fill="#1d2939">',
             f'<text x="24" y="27" font-size="17">Adaptive latency · {escape(workload)}</text>',
             '<text x="24" y="48">Blue: median · Gray: p95 · microseconds</text>']
    for index, entry in enumerate(series):
        y = 66 + 53 * index
        lines.append(f'<text x="24" y="{y + 14}">{escape(entry["inspector_mode"])}</text>')
        for metric, color, offset in (("median_us", "#2563eb", 0), ("p95_us", "#60758f", 20)):
            time = entry[metric]
            width = time * scale
            lines.append(f'<rect x="222" y="{y + offset}" width="{width:.2f}" height="13" fill="{color}"/>')
            lines.append(f'<text x="{230 + width:.2f}" y="{y + offset + 11}">{time:.2f}</text>')
    lines.extend(("</g>", "</svg>"))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def summarize_comparison(path, plot=False):
    directory = path.parent
    if path.name == "model_comparison.csv":
        manifest = json.loads((directory / "model_comparison_manifest.json").read_text(encoding="utf-8"))
        inspectors = manifest["inspector_modes"]
        section = "fixed_activation_layers"
        workloads = {"model_forward": report_workload(
            read_rows(path), inspectors, read_rows(directory / "model_comparison_decisions.csv")),
            section: report_workload(read_rows(directory / "model_layer_comparison.csv"), inspectors)}
    else:
        manifest = json.loads((directory / "benchmark_manifest.json").read_text(encoding="utf-8"))
        section = "projection"
        workloads = {section: report_workload(read_rows(path), manifest["inspector_modes"])}
    output = {"manifest": manifest, "workloads": workloads}
    checkpoint_path = directory / "checkpoint.json"
    if checkpoint_path.is_file() and section == "projection":
        checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        output["checkpoint"] = {key: checkpoint[key] for key in ("repo", "revision", "tensor", "export_sha256", "activations")}
        capture = checkpoint.get("prompt_capture")
        if capture:
            output["checkpoint"]["activation_sha256"] = {
                split: metadata["activation_sha256"] for split, metadata in capture["splits"].items()}
    (directory / "comparison_summary.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    rows = [{"workload": workload, **entry} for workload, entries in workloads.items() for entry in entries]
    fields = list(dict.fromkeys(key for row in rows for key in row if key != "inspection_rejections"))
    with (directory / "comparison_summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    if plot:
        write_plot(directory / "comparison_latency.svg", section.replace("_", " "), workloads[section])
    print(f"Saved comparison summary in {directory}")
    return output

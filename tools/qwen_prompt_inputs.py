"""Capture prompt-prefill inputs at one Qwen attention projection."""

from collections import Counter
import hashlib
import json
import math
import random
from statistics import quantiles


STRESS_CONDITIONS = ("clean", "sparse-spikes", "mixed-scale")
SPIKE_FRACTION = 0.005
SPIKE_RMS_FACTOR = 40
MIXED_HIGH_FACTOR = 6
MIXED_LOW_FACTOR = 0.5


def load_prompts(contents):
    entries = []
    seen_ids, seen_texts = set(), set()
    for line, value in enumerate(contents.decode("utf-8").splitlines(), start=1):
        if not value.strip():
            continue
        try:
            record = json.loads(value)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid prompt JSON at line {line}: {exc.msg}") from exc
        if not isinstance(record, dict) or any(not isinstance(record.get(key), str) or not record[key].strip()
                                                for key in ("id", "split", "category", "text")):
            raise ValueError(f"Prompt line {line} requires nonempty id, split, category, and text strings")
        if record["split"] not in ("calibration", "evaluation"):
            raise ValueError(f"Invalid split at prompt line {line}: {record['split']}")
        text_key = " ".join(record["text"].casefold().split())
        if record["id"] in seen_ids or text_key in seen_texts:
            raise ValueError(f"Duplicate prompt ID or text at line {line}")
        seen_ids.add(record["id"])
        seen_texts.add(text_key)
        entries.append(record)
    return entries


def label_distributions(splits):
    calibration = splits["calibration"]["windows"]
    low_rms, _, _, high_rms = quantiles([window["rms"] for window in calibration], n=5, method="inclusive")
    high_peak_ratio = quantiles([window["peak_to_rms"] for window in calibration], n=5, method="inclusive")[-1]
    high_row_spread = quantiles([window["row_rms_spread"] for window in calibration], n=5, method="inclusive")[-1]
    for stats in splits.values():
        counts = Counter()
        for window in stats["windows"]:
            if window.get("condition", "clean") != "clean":
                continue
            if window["peak_to_rms"] > high_peak_ratio:
                label = "outlier-dominated"
            elif window["row_rms_spread"] > high_row_spread:
                label = "mixed-scale"
            elif window["rms"] > high_rms:
                label = "high-scale"
            elif window["rms"] < low_rms:
                label = "low-scale"
            else:
                label = "typical"
            window["distribution"] = label
            counts[label] += 1
        stats["distribution_counts"] = dict(counts)
    return {"fit_split": "calibration", "rms_p20": low_rms, "rms_p80": high_rms,
            "peak_to_rms_p80": high_peak_ratio, "row_rms_spread_p80": high_row_spread}


def describe_window(values):
    import numpy as np

    row_power = np.mean(np.square(values, dtype=np.float64), axis=1)
    rms = math.sqrt(float(np.mean(row_power)))
    if not math.isfinite(rms):
        raise ValueError("Activation values must be finite")
    low, high = map(float, np.quantile(np.sqrt(row_power), [0.1, 0.9]))
    return {"rms": rms, "peak_to_rms": float(np.abs(values).max()) / rms if rms else 0.0,
            "row_rms_spread": (high - low) / (high + low) if high + low else 0.0}


def stress_variants(values, rms, seed, pair_id):
    import numpy as np

    rng = np.random.default_rng([seed, pair_id])
    spikes = values.copy()
    flat = spikes.reshape(-1)
    positions = rng.choice(flat.size, size=math.ceil(flat.size * SPIKE_FRACTION), replace=False)
    selected = flat[positions]
    flat[positions] = np.copysign(np.maximum(np.abs(selected), rms * SPIKE_RMS_FACTOR), selected)

    mixed = values * np.float32(MIXED_LOW_FACTOR)
    high_rows = rng.choice(len(values), size=max(1, len(values) // 4), replace=False)
    mixed[high_rows] = values[high_rows] * MIXED_HIGH_FACTOR

    conditions = list(zip(STRESS_CONDITIONS, (values, spikes, mixed)))
    offset = pair_id % len(conditions)
    return conditions[offset:] + conditions[:offset]


def capture_inputs(args, snapshot, directory, width):
    import numpy as np
    import torch
    import transformers

    contents = args.prompts.read_bytes()
    prompts = load_prompts(contents)
    counts = Counter(prompt["split"] for prompt in prompts)
    cal_windows = counts["calibration"] * args.windows_per_prompt
    eval_windows = counts["evaluation"] * args.windows_per_prompt
    replay_count = eval_windows * (len(STRESS_CONDITIONS) if args.prompt_stress else 1)
    if not 8 <= cal_windows <= 4096 or not 1 <= replay_count <= 4096:
        raise ValueError(f"Native limits are 8–4096 calibration and 1–4096 evaluation windows; "
                         f"this run requests {cal_windows} calibration windows and {replay_count} evaluation replays")
    random.Random(args.seed).shuffle(prompts)

    tokenizer = transformers.AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    tokens = []
    seen_tokens = set()
    minimum_tokens = args.batch * args.windows_per_prompt
    for prompt in prompts:
        full_ids = tokenizer.encode(prompt["text"], add_special_tokens=False, verbose=False)
        ids = tuple(full_ids[:args.max_prompt_tokens])
        if len(ids) < minimum_tokens:
            raise ValueError(f"Prompt {prompt['id']} has {len(ids)} tokens; needs {minimum_tokens}. Reduce --batch or --windows-per-prompt.")
        if ids in seen_tokens:
            raise ValueError(f"Prompt {prompt['id']} duplicates another prompt after tokenization and truncation")
        seen_tokens.add(ids)
        tokens.append((ids, len(full_ids)))

    torch.set_num_threads(args.threads)
    print(f"Loading Qwen in BF16 to capture {len(prompts)} text prompts ({args.threads} CPU threads)", flush=True)
    model = transformers.AutoModel.from_pretrained(
        snapshot, dtype=torch.bfloat16, local_files_only=True, use_safetensors=True,
    ).eval()
    target = model.get_submodule(f"layers.{args.layer}.self_attn.{args.projection}")

    class Captured(Exception):
        """Stop the forward pass before executing the selected projection."""

    activations = None

    def take_input(_module, inputs):
        nonlocal activations
        activations = inputs[0].detach()
        raise Captured

    files = {split: directory / f"{split}.f32" for split in ("calibration", "evaluation")}
    split_metadata = {
        split: {"prompt_count": counts[split], "tokens_processed": 0, "source_window_count": 0,
                "token_rows": 0, "windows": []}
        for split in files
    }
    digests = {split: hashlib.sha256() for split in files}
    with target.register_forward_pre_hook(take_input), torch.inference_mode(), \
            files["calibration"].open("wb") as calibration, files["evaluation"].open("wb") as evaluation:
        streams = {"calibration": calibration, "evaluation": evaluation}
        for number, (prompt, (ids, original_length)) in enumerate(zip(prompts, tokens), start=1):
            activations = None
            try:
                model(input_ids=torch.tensor([ids], dtype=torch.long), use_cache=False)
            except Captured:
                pass
            if activations is None or tuple(activations.shape) != (1, len(ids), width):
                raise RuntimeError(f"Unexpected projection input shape for prompt {prompt['id']}")

            split = prompt["split"]
            stats = split_metadata[split]
            stats["tokens_processed"] += len(ids)
            span = len(ids) - args.batch
            for index in range(args.windows_per_prompt):
                start = span // 2 if args.windows_per_prompt == 1 else index * span // (args.windows_per_prompt - 1)
                end = start + args.batch
                values = np.ascontiguousarray(activations[0, start:end].float().numpy(), dtype="<f4")
                pair_id = stats["source_window_count"]
                clean = describe_window(values)
                variants = [("clean", values)]
                if args.prompt_stress and split == "evaluation":
                    variants = stress_variants(values, clean["rms"], args.seed, pair_id)
                for condition, variant in variants:
                    descriptors = clean if condition == "clean" else describe_window(variant)
                    payload = memoryview(variant).cast("B")
                    streams[split].write(payload)
                    digests[split].update(payload)
                    stats["windows"].append({"sample": len(stats["windows"]), "prompt_id": prompt["id"],
                                             "category": prompt["category"], "original_prompt_tokens": original_length,
                                             "processed_prompt_tokens": len(ids), "start_token": start, "end_token": end,
                                             "condition": condition, "pair_id": pair_id, **descriptors})
                    stats["token_rows"] += args.batch
                stats["source_window_count"] += 1
            if number % 8 == 0 or number == len(prompts):
                print(f"Captured prompt {number}/{len(prompts)}", flush=True)

    for split, stats in split_metadata.items():
        stats["window_count"] = len(stats["windows"])
        stats["activation_sha256"] = digests[split].hexdigest()
    provenance = {"source": args.prompts.name, "sha256": hashlib.sha256(contents).hexdigest(),
                  "capture_dtype": "bfloat16", "threads": args.threads, "max_prompt_tokens": args.max_prompt_tokens,
                  "tokens_per_window": args.batch, "windows_per_prompt": args.windows_per_prompt,
                  "prompt_order_seed": args.seed,
                  "torch_version": torch.__version__, "transformers_version": transformers.__version__,
                  "distribution_cutoffs": label_distributions(split_metadata),
                  "splits": split_metadata}
    if args.prompt_stress:
        provenance["stress"] = {"conditions": STRESS_CONDITIONS, "spike_fraction": SPIKE_FRACTION,
                                "spike_minimum_clean_rms_multiple": SPIKE_RMS_FACTOR,
                                "mixed_high_rows": max(1, args.batch // 4), "mixed_high_multiplier": MIXED_HIGH_FACTOR,
                                "mixed_low_multiplier": MIXED_LOW_FACTOR, "order": "rotate conditions by pair_id"}
    return files, provenance

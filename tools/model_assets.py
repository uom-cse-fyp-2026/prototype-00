"""Fetch Qwen3-8B, generate text on CPU, or benchmark a native projection."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parent.parent
REQUIREMENTS = ROOT / "configs/model-requirements.txt"
GENERATION_REQUIREMENTS = ROOT / "configs/qwen-generation-requirements.txt"
PROMPT_SUITE = ROOT / "examples/qwen_prompts.jsonl"
MODEL = "qwen3-8b"
REPO = "Qwen/Qwen3-8B"
REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
HF_ROOT = ROOT / ".deps/huggingface"
CACHE = HF_ROOT / "hub"
INDEX = "model.safetensors.index.json"
FILES = ("LICENSE", "config.json", "generation_config.json", "merges.txt",
         "tokenizer.json", "tokenizer_config.json", "vocab.json", INDEX,
         *(f"model-{part:05d}-of-00005.safetensors" for part in range(1, 6)))


def enter_model_environment(generation=False):
    requirements = [REQUIREMENTS]
    if generation:
        requirements.append(GENERATION_REQUIREMENTS)
    digest = hashlib.sha256(b"\0".join(file.read_bytes() for file in requirements)).hexdigest()[:16]
    environment = ROOT / ".deps/model-envs" / digest
    if Path(sys.prefix).resolve() == environment:
        return
    python = environment / "bin/python"
    ready = environment / "requirements-installed"
    environment.mkdir(parents=True, exist_ok=True)
    with (environment / "install.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not ready.is_file() or not python.is_file():
            subprocess.run([sys.executable, "-m", "venv", environment], check=True)
            command = [python, "-m", "pip", "install", "--only-binary=:all:"]
            for file in requirements:
                command.extend(("-r", file))
            subprocess.run(command, check=True, stdout=sys.stderr)
            ready.touch()
    os.execv(python, [str(python), str(Path(__file__).resolve()), *sys.argv[1:]])


def checkpoint(offline=False):
    os.environ.setdefault("HF_XET_CACHE", str(HF_ROOT / "xet"))
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    def resolve(local_only, workers=1):
        return Path(snapshot_download(repo_id=REPO, revision=REVISION, cache_dir=CACHE,
                                      allow_patterns=list(FILES), max_workers=workers, local_files_only=local_only,
                                      token=False))

    try:
        cached = resolve(True)
    except LocalEntryNotFoundError:
        cached = None
    if cached is not None and all((cached / name).is_file() for name in FILES):
        return cached
    if offline:
        raise RuntimeError(f"Checkpoint is incomplete. Run just model-fetch {MODEL} on the VM.")

    workers = int(os.environ.get("NM_MODEL_DOWNLOAD_WORKERS", "5"))
    if workers < 1:
        raise ValueError("NM_MODEL_DOWNLOAD_WORKERS must be a positive integer")
    # The allowlist bounds the number of useful workers even for very large overrides.
    workers = min(workers, len(FILES))
    print(f"Fetching {REPO}@{REVISION} (~16.4 GB) into {CACHE} with {workers} parallel file workers", flush=True)
    cached = resolve(False, workers)
    if not all((cached / name).is_file() for name in FILES):
        raise RuntimeError(f"Incomplete snapshot at {cached}. Retry just model-fetch {MODEL}.")
    return cached


def generate(args):
    snapshot = checkpoint(offline=True)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

    torch.set_num_threads(args.threads)
    print(f"Loading {REPO} on CPU ({args.dtype}, {args.threads} threads)", file=sys.stderr, flush=True)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    inputs = tokenizer.apply_chat_template(
        [{"role": "user", "content": args.prompt}], add_generation_prompt=True,
        enable_thinking=False, tokenize=True, return_dict=True, return_tensors="pt",
    )
    model = AutoModelForCausalLM.from_pretrained(
        snapshot, dtype=getattr(torch, args.dtype), local_files_only=True, use_safetensors=True,
    ).eval()
    defaults = model.generation_config
    settings = GenerationConfig(max_new_tokens=args.max_new_tokens, do_sample=False,
                                bos_token_id=defaults.bos_token_id, eos_token_id=defaults.eos_token_id,
                                pad_token_id=tokenizer.pad_token_id)
    with torch.inference_mode():
        output = model.generate(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"],
                                generation_config=settings)
    print(tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))


def export_projection(snapshot, layer, projection, destination):
    import ml_dtypes
    import numpy as np
    from safetensors import safe_open

    key = f"model.layers.{layer}.self_attn.{projection}.weight"
    shard = json.loads((snapshot / INDEX).read_text(encoding="utf-8"))["weight_map"].get(key)
    if shard not in FILES or not shard.endswith(".safetensors"):
        raise ValueError(f"Missing or invalid shard for {key}")
    with safe_open(snapshot / shard, framework="numpy") as reader:
        tensor = reader.get_tensor(key)
        if tensor.ndim != 2 or tensor.dtype != np.dtype(ml_dtypes.bfloat16):
            raise ValueError(f"Expected a BF16 matrix for {key}")
        weights = np.ascontiguousarray(tensor, dtype="<f4")
    weights.tofile(destination)
    return {"repo": REPO, "revision": REVISION, "tensor": key, "shard": shard,
            "weight_shape": list(weights.shape), "export_dtype": "float32_le",
            "export_sha256": hashlib.sha256(memoryview(weights).cast("B")).hexdigest(),
            "activations": "synthetic"}


def benchmark(args, binary):
    snapshot = checkpoint(offline=True)
    results = args.results.resolve()
    if results.exists():
        raise ValueError(f"Benchmark requires a new results directory: {results}")
    with tempfile.TemporaryDirectory(prefix="nm-projection-", dir=CACHE.parent) as directory:
        weights = Path(directory) / "weights.f32"
        metadata = export_projection(snapshot, args.layer, args.projection, weights)
        rows, columns = metadata["weight_shape"]
        calibration_samples, evaluation_samples = args.calibration_samples, args.samples
        activation_options = []
        if args.prompts is not None:
            from qwen_prompt_inputs import capture_inputs

            files, capture = capture_inputs(args, snapshot, Path(directory), columns)
            calibration_samples = capture["splits"]["calibration"]["window_count"]
            evaluation_samples = capture["splits"]["evaluation"]["window_count"]
            activation_options = ["--calibration-inputs", str(files["calibration"]),
                                  "--evaluation-inputs", str(files["evaluation"])]
            source = "qwen_prompt_prefill_with_paired_stress" if args.prompt_stress else "qwen_prompt_prefill"
            metadata.update(activations=source, prompt_capture=capture)
        command = [str(binary), "projection-bench", "--weights", str(weights), "--results", str(results),
                   "--input", str(columns), "--output", str(rows), "--backend", args.backend,
                   "--batch", str(args.batch), "--group", str(args.group), "--seed", str(args.seed),
                   "--samples", str(calibration_samples), "--evaluation-samples", str(evaluation_samples),
                   "--repeats", str(args.repeats), "--warmup", str(args.warmup), *activation_options]
        if args.compare_inspectors:
            command.append("--compare-inspectors")
        elif args.inspector is not None:
            command.extend(("--inspector", args.inspector))
        if args.sampled:
            command.append("--sampled")
        if args.profile_inspector:
            command.append("--profile-inspector")
        print(f"Benchmarking {metadata['tensor']} ({rows} x {columns}) with {metadata['activations']} activations", flush=True)
        subprocess.run(command, cwd=ROOT, check=True)
    (results / "checkpoint.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Saved checkpoint provenance to {results / 'checkpoint.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    fetch = subparsers.add_parser("fetch")
    fetch.add_argument("model", choices=(MODEL,))
    generation = subparsers.add_parser("generate")
    generation.add_argument("--prompt", required=True)
    generation.add_argument("--max-new-tokens", type=int, default=32)
    default_threads = min(8, len(os.sched_getaffinity(0)))
    generation.add_argument("--threads", type=int, default=default_threads)
    generation.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    bench = subparsers.add_parser("benchmark")
    bench.add_argument("--binary", type=Path, required=True, help=argparse.SUPPRESS)
    bench.add_argument("--results", type=Path, required=True)
    bench.add_argument("--layer", type=int, choices=range(36), default=0, metavar="0-35")
    bench.add_argument("--projection", choices=("q_proj", "k_proj", "v_proj", "o_proj"), default="k_proj")
    bench.add_argument("--backend", choices=("mlir", "scalar"), default="mlir")
    inspector = bench.add_mutually_exclusive_group()
    inspector.add_argument("--inspector", choices=("unified", "hierarchical_eager", "hierarchical_selective", "unified_optimized", "hierarchical_cached"))
    inspector.add_argument("--compare-inspectors", action="store_true")
    bench.add_argument("--profile-inspector", action="store_true")
    bench.add_argument("--batch", type=int, default=8, help="activation rows per sample (default: 8)")
    bench.add_argument("--group", type=int, default=32)
    bench.add_argument("--seed", type=int, default=4533)
    bench.add_argument("--calibration-samples", type=int, help="synthetic calibration samples (default: 128)")
    bench.add_argument("--samples", type=int, help="synthetic evaluation samples (default: 256)")
    bench.add_argument("--repeats", type=int, default=3)
    bench.add_argument("--warmup", type=int, default=1)
    bench.add_argument("--sampled", action="store_true")
    bench.add_argument("--prompts", nargs="?", const=PROMPT_SUITE, type=Path, metavar="JSONL",
                       help="capture real prefill activations using the bundled or specified prompt suite")
    bench.add_argument("--prompt-stress", action="store_true",
                       help="replay every held-out prompt window clean, with spikes, and with mixed row scales")
    bench.add_argument("--windows-per-prompt", type=int, default=3)
    bench.add_argument("--max-prompt-tokens", type=int, default=256)
    bench.add_argument("--threads", type=int, default=default_threads, help="CPU threads for prompt capture")
    args = parser.parse_args()
    if args.command == "generate":
        if not args.prompt.strip() or args.max_new_tokens < 1 or args.threads < 1:
            generation.error("provide a nonempty prompt and positive token and thread counts")
    if args.command == "benchmark":
        if args.seed < 0:
            bench.error("--seed must be nonnegative")
        if args.prompt_stress and (args.prompts is None or args.batch < 2):
            bench.error("--prompt-stress requires --prompts and at least two rows per window")
        if args.prompts is not None:
            if args.samples is not None or args.calibration_samples is not None:
                bench.error("prompt sample counts come from the suite and --windows-per-prompt")
            if min(args.batch, args.threads, args.windows_per_prompt, args.max_prompt_tokens) < 1:
                bench.error("batch, threads, window count, and prompt length must be positive")
            if args.batch * args.windows_per_prompt > args.max_prompt_tokens:
                bench.error("prompt length must allow a full set of non-overlapping windows")
        else:
            args.calibration_samples = 128 if args.calibration_samples is None else args.calibration_samples
            args.samples = 256 if args.samples is None else args.samples
    wants_torch = args.command == "generate" or (args.command == "benchmark" and args.prompts is not None)
    enter_model_environment(generation=wants_torch)
    if args.command == "fetch":
        print(f"Checkpoint ready: {checkpoint()}", flush=True)
    elif args.command == "generate":
        generate(args)
    else:
        benchmark(args, args.binary)


if __name__ == "__main__":
    # Bash background commands can inherit SIGINT ignored.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
    except subprocess.CalledProcessError as error:
        sys.exit(error.returncode)
    except Exception as error:
        print(f"Model task failed: {error}", file=sys.stderr)
        sys.exit(1)

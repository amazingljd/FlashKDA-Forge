import argparse
import hashlib
import json
import math
import os
import statistics
import time
from pathlib import Path

import torch

import flash_kda
import flashkda_C
from kda_reference import TRITON_REVISION, error_metrics, invoke, make_pool, prepare


def percentile(values, q):
    ordered = sorted(values)
    return ordered[max(0, math.ceil(q * len(ordered)) - 1)]


def summarize(samples):
    return {
        "mean_ms": statistics.mean(samples),
        "p50_ms": percentile(samples, 0.50),
        "p95_ms": percentile(samples, 0.95),
        "p99_ms": percentile(samples, 0.99),
        "min_ms": min(samples),
        "max_ms": max(samples),
        "std_ms": statistics.stdev(samples) if len(samples) > 1 else 0.0,
        "sample_count": len(samples),
    }


def benchmark(suite, entries, offsets, mode, args):
    prepared = [prepare(suite, entry, offsets) for entry in entries] if mode == "kernel_entry" else None
    index = 0
    for _ in range(args.warmup):
        pool_index = index % len(entries)
        entry = entries[pool_index]
        entry["v"].copy_(entry["v_original"])
        invoke(suite, entry, offsets, mode, prepared[pool_index] if prepared is not None else None)
        index += 1
    torch.cuda.synchronize()
    samples = []
    for _ in range(args.repeats):
        starts = [torch.cuda.Event(enable_timing=True) for _ in range(args.iters)]
        ends = [torch.cuda.Event(enable_timing=True) for _ in range(args.iters)]
        for iteration in range(args.iters):
            pool_index = index % len(entries)
            entry = entries[pool_index]
            entry["v"].copy_(entry["v_original"])
            starts[iteration].record()
            invoke(suite, entry, offsets, mode, prepared[pool_index] if prepared is not None else None)
            ends[iteration].record()
            index += 1
        torch.cuda.synchronize()
        samples.extend(start.elapsed_time(end) for start, end in zip(starts, ends))
    return summarize(samples)


def correctness_gate(entries, offsets):
    entry = entries[0]
    entry["v"].copy_(entry["v_original"])
    expected_output, expected_state = invoke("triton", entry, offsets, "full_adapter")
    expected_output = expected_output.detach().clone()
    expected_state = expected_state.detach().clone()
    entry["v"].copy_(entry["v_original"])
    output, state = invoke("forge", entry, offsets, "full_adapter")
    torch.cuda.synchronize()
    result = {
        "output": error_metrics(output, expected_output),
        "final_state": error_metrics(state, expected_state),
        "output_finite": bool(torch.isfinite(output).all().item()),
        "state_finite": bool(torch.isfinite(state).all().item()),
    }
    result["pass"] = (
        result["output_finite"] and result["state_finite"]
        and result["output"]["rmse_ratio"] < 0.08
        and result["final_state"]["rmse_ratio"] < 0.08
    )
    if not result["pass"]:
        raise RuntimeError(f"correctness gate failed: {result}")
    return result


def cache_config():
    keys = ("VLLM_CACHE_ROOT", "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR")
    return {
        "paths": {key: os.environ.get(key) for key in keys},
        "persistent_cache_hit_status": "unobserved",
        "note": "No cache was cleared. Null means not explicitly set; the library default is unknown to this record.",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", required=True, choices=("forge", "triton"))
    parser.add_argument("--tracks", default="ordinary,steep16,steep91")
    parser.add_argument("--lengths", default="16,64,1024,4096,8192")
    parser.add_argument("--modes", default="kernel_entry,full_adapter")
    parser.add_argument("--heads", type=int, default=16)
    parser.add_argument("--pool-size", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261205)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.pool_size < 2:
        raise ValueError("pool-size must be at least two")
    extension = Path(flashkda_C.__file__)
    result = {
        "schema_version": 1,
        "project": "FlashKDA-Forge",
        "suite": args.suite,
        "config": vars(args),
        "device": torch.cuda.get_device_name(0),
        "capability": torch.cuda.get_device_capability(0),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "torch": torch.__version__,
        "triton_reference_revision": TRITON_REVISION,
        "flash_kda_path": flash_kda.__file__,
        "extension_path": str(extension),
        "extension_sha256": hashlib.sha256(extension.read_bytes()).hexdigest(),
        "loaded_extension_used_for_forward": args.suite == "forge",
        "timing": "CUDA Events per invocation; four-input pool by default; repeats*iters",
        "mode_definitions": {
            "kernel_entry": "Q/K prepared outside timing; public entry and workspace behavior inside",
            "full_adapter": "Q/K normalization, contiguous handling, public entry and workspace behavior inside",
        },
        "vllm_compilation_mode": None,
        "compilation_mode_source": "not_applicable_no_vllm_engine_in_this_operator_process",
        "compilation_sec": None,
        "compilation_note": "Triton JIT may run for reference helpers; no compiler-entry timing was collected",
        "profiler": False,
        "cache": cache_config(),
        "rows": [],
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    for length in [int(value) for value in args.lengths.split(",")]:
        for track in args.tracks.split(","):
            entries, offsets = make_pool(length, args.heads, args.pool_size, track, args.seed + length)
            check = correctness_gate(entries, offsets) if args.suite == "forge" else None
            for mode in args.modes.split(","):
                started = time.monotonic()
                timing = benchmark(args.suite, entries, offsets, mode, args)
                row = {
                    "length": length,
                    "heads": args.heads,
                    "track": track,
                    "mode": mode,
                    "suite": args.suite,
                    **timing,
                    "wall_sec": time.monotonic() - started,
                }
                if check is not None:
                    row["correctness_vs_triton"] = check
                result["rows"].append(row)
                output.write_text(json.dumps(result, indent=2) + "\n")
                print(json.dumps(row), flush=True)
            del entries
            torch.cuda.empty_cache()
    result["pass"] = True
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"json": str(output), "rows": len(result["rows"]), "pass": True}), flush=True)


if __name__ == "__main__":
    main()

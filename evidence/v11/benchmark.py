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
try:
    import flashkda_C
except ModuleNotFoundError:
    import flash_kda_C as flashkda_C
from vllm_kda_reference import error_metrics
from vllm_kda_reference import invoke as safe_invoke
from vllm_kda_reference import make_pool, prepare as safe_prepare


D = 128


def percentile(values, q):
    ordered = sorted(values)
    return ordered[max(0, math.ceil(q * len(ordered)) - 1)]


def summarize(samples):
    return {
        "mean_ms": statistics.mean(samples), "p50_ms": percentile(samples, 0.50),
        "p95_ms": percentile(samples, 0.95), "p99_ms": percentile(samples, 0.99),
        "min_ms": min(samples), "max_ms": max(samples),
        "std_ms": statistics.stdev(samples) if len(samples) > 1 else 0.0,
        "sample_count": len(samples),
    }


def contiguous(entry):
    return (
        entry["q"].contiguous(), entry["k"].contiguous(), entry["v"].contiguous(),
        entry["raw_g"].contiguous(), entry["beta"].contiguous(),
        entry["A_log"].contiguous(), entry["dt_bias"].contiguous(),
        entry["initial_state"].contiguous(),
    )


def adapter_invoke(entry, offsets, mode, prepared):
    q_raw, k_raw, v, gate_raw, beta_raw, a_log, dt_bias, initial = contiguous(entry)
    if mode == "kernel_entry":
        q, k, gate, beta, cu = prepared
    else:
        q, k, gate, beta, cu = q_raw, k_raw, gate_raw, beta_raw, offsets["cu64"]
    flash_kda.fwd_adapter(
        q, k, v, gate, beta, D**-0.5, entry["out"], A_log=a_log, dt_bias=dt_bias,
        lower_bound=None, initial_state=initial, final_state=entry["final_state"],
        cu_seqlens=cu, qk_normalized=mode == "kernel_entry",
    )
    return entry["out"], entry["final_state"]


def run_invoke(suite, entry, offsets, mode, prepared):
    if suite in ("adapter", "v1", "v2"):
        return adapter_invoke(entry, offsets, mode, prepared)
    provider = {"strong": "kda_h100", "flashkda": "flashkda", "triton": "triton"}[suite]
    return safe_invoke(provider, entry, offsets, mode, prepared)


def prepare(suite, entry, offsets):
    if suite in ("adapter", "v1", "v2", "strong"):
        return safe_prepare("kda_h100", entry, offsets)
    return safe_prepare(suite, entry, offsets)


def benchmark(suite, entries, offsets, mode, args):
    prepared = [prepare(suite, entry, offsets) for entry in entries] if mode == "kernel_entry" else None
    index = 0
    for _ in range(args.warmup):
        pool_index = index % len(entries)
        entry = entries[pool_index]
        entry["v"].copy_(entry["v_original"])
        run_invoke(suite, entry, offsets, mode, prepared[pool_index] if prepared is not None else None)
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
            run_invoke(suite, entry, offsets, mode, prepared[pool_index] if prepared is not None else None)
            ends[iteration].record()
            index += 1
        torch.cuda.synchronize()
        samples.extend(start.elapsed_time(end) for start, end in zip(starts, ends))
    return summarize(samples)


def correctness_gate(suite, entries, offsets):
    if suite == "triton":
        return None
    entry = entries[0]
    entry["v"].copy_(entry["v_original"])
    expected_output, expected_state = safe_invoke("triton", entry, offsets, "full_adapter")
    expected_output = expected_output.detach().clone()
    expected_state = expected_state.detach().clone()
    entry["v"].copy_(entry["v_original"])
    output, state = run_invoke(suite, entry, offsets, "full_adapter", None)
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
        raise RuntimeError(f"correctness gate failed for {suite}: {result}")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", required=True, choices=("adapter", "strong", "v1", "v2", "flashkda", "triton"))
    parser.add_argument("--tracks", default="ordinary,steep16")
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
    extension = Path(flashkda_C.__file__)
    result = {
        "schema_version": 1, "suite": args.suite, "config": vars(args),
        "device": torch.cuda.get_device_name(0), "capability": torch.cuda.get_device_capability(0),
        "device_uuid": os.environ.get("CUDA_VISIBLE_DEVICES"), "torch": torch.__version__,
        "flash_kda_path": flash_kda.__file__, "extension_path": str(extension),
        "extension_sha256": hashlib.sha256(extension.read_bytes()).hexdigest(),
        "loaded_extension_used_for_forward": args.suite != "triton",
        "timing": "CUDA Events per invocation; four-input pool; mean/P50/P95 over repeats*iters",
        "mode_definitions": {
            "kernel_entry": "provider-native Q/K prepared outside timing; public entry and per-call workspace behavior inside",
            "full_adapter": "required external or in-K1 Q/K normalization, contiguous handling, public entry and per-call workspace behavior inside; pre-existing cu64 for KDA/FlashKDA",
        },
        "rows": [],
    }
    output = Path(args.output)
    for length in [int(value) for value in args.lengths.split(",")]:
        for track in args.tracks.split(","):
            entries, offsets = make_pool(length, args.heads, args.pool_size, track, args.seed + length)
            check = correctness_gate(args.suite, entries, offsets)
            for mode in args.modes.split(","):
                started = time.monotonic()
                timing = benchmark(args.suite, entries, offsets, mode, args)
                row = {
                    "length": length, "heads": args.heads, "track": track,
                    "mode": mode, "suite": args.suite, **timing,
                    "wall_sec": time.monotonic() - started,
                }
                if check is not None:
                    row["correctness_vs_triton"] = check
                result["rows"].append(row)
                output.write_text(json.dumps(result, indent=2) + "\n")
                print(json.dumps(row), flush=True)
            del entries
            torch.cuda.empty_cache()
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"json": str(output), "rows": len(result["rows"])}), flush=True)


if __name__ == "__main__":
    main()

import argparse
import json
import math
import statistics
import time
from pathlib import Path

import torch

from vllm.models.kimi_k3.nvidia.ops.third_party.kda import chunk_kda_with_fused_gate
from vllm.third_party.flash_linear_attention.ops.kda import fused_kda_gate, l2norm_fwd


ROOT = Path(__file__).resolve().parent
PROVIDERS = ("kda_h100", "flashkda", "cudnn")
REVISIONS = {
    "triton": "5df63a7203cdb9328d824a27b682e77c7b9928be",
    "kda_h100": "6b1ae67de03bdc0728eb9ff6266940b36b39df60+flash-exact-inv-port+fp32-carry",
    "flashkda": "b8a96a6db49e785ba0ee103e9d87d2588ffcc4f2+83310a25ef9c789e5f51c8af4ae5a0c5c0116c6d",
    "cudnn": "0fb378e695ab39f85428388460c38c4791d6ef2a+hopper-steep-safe",
}


def percentile(values, q):
    ordered = sorted(values)
    return ordered[max(0, math.ceil(q * len(ordered)) - 1)]


def make_pool(length, heads, pool_size, track, seed):
    entries = []
    for index in range(pool_size):
        generator = torch.Generator().manual_seed(seed + 1009 * index)

        def tensor(shape, dtype=torch.bfloat16):
            return torch.randn(shape, generator=generator, dtype=torch.float32).to(dtype).cuda()

        q = tensor((1, length, heads, 128))
        k = tensor((1, length, heads, 128))
        if track == "ill_conditioned":
            q = (tensor((1, 1, heads, 128)) + 0.01 * q).contiguous()
            k = (tensor((1, 1, heads, 128)) + 0.01 * k).contiguous()
        v = tensor((1, length, heads, 128))
        raw_g = tensor((1, length, heads, 128))
        a_log = torch.rand((heads,), generator=generator, dtype=torch.float32).cuda()
        dt_bias = torch.rand((heads, 128), generator=generator, dtype=torch.float32).cuda()
        if track.startswith("steep"):
            raw_g.fill_(float(track.removeprefix("steep")))
            a_log.zero_()
            dt_bias.zero_()
        elif track in ("mixed", "ill_conditioned"):
            raw_g[..., ::17] = 16
            raw_g[:, 1::16, :, 1::19] = 91
        entries.append(
            {
                "q": q,
                "k": k,
                "v": v,
                "v_original": v.clone(),
                "raw_g": raw_g,
                "beta": tensor((1, length, heads)),
                "A_log": a_log,
                "dt_bias": dt_bias,
                "initial_state": tensor((1, heads, 128, 128), torch.float32) * 0.1,
                "final_state": torch.empty((1, heads, 128, 128), dtype=torch.float32, device="cuda"),
                "out": torch.empty_like(v),
            }
        )
    return entries, {
        "cu32": torch.tensor([0, length], dtype=torch.int32, device="cuda"),
        "cu64": torch.tensor([0, length], dtype=torch.int64, device="cuda"),
    }


def prepare(provider, entry, offsets):
    q = entry["q"]
    k = entry["k"]
    gate = entry["raw_g"]
    beta = entry["beta"]
    if provider == "kda_h100":
        q = l2norm_fwd(q.contiguous()).contiguous()
        k = l2norm_fwd(k.contiguous()).contiguous()
    elif provider == "cudnn":
        gate = fused_kda_gate(
            gate.reshape(gate.shape[1], -1),
            entry["A_log"],
            128,
            g_bias=entry["dt_bias"],
            lower_bound=None,
        ).reshape(gate.shape)
        beta = beta.float().sigmoid()
    cu = offsets["cu32"] if provider in ("triton", "cudnn") else offsets["cu64"]
    return q, k, gate, beta, cu


def invoke(provider, entry, offsets, mode, prepared=None):
    if mode == "full_adapter":
        q, k, gate, beta, cu = prepare(provider, entry, offsets)
    else:
        q, k, gate, beta, cu = prepared
    if provider == "triton":
        return chunk_kda_with_fused_gate(
            q=q,
            k=k,
            v=entry["v"],
            raw_g=gate,
            raw_beta=beta,
            A_log=entry["A_log"],
            g_bias=entry["dt_bias"],
            scale=128**-0.5,
            initial_state=entry["initial_state"],
            output_final_state=True,
            lower_bound=None,
            use_qk_l2norm_in_kernel=True,
            cu_seqlens=cu,
        )
    if provider in ("kda_h100", "flashkda"):
        import flash_kda

        kwargs = {"gate_mode": "softplus"} if provider == "flashkda" else {}
        flash_kda.fwd(
            q,
            k,
            entry["v"],
            gate,
            beta,
            128**-0.5,
            entry["out"],
            A_log=entry["A_log"],
            dt_bias=entry["dt_bias"],
            lower_bound=None,
            initial_state=entry["initial_state"],
            final_state=entry["final_state"],
            cu_seqlens=cu,
            **kwargs,
        )
        return entry["out"], entry["final_state"]
    from cudnn.linear_attention.ops import kimi_delta_attention

    output, final_state = kimi_delta_attention(
        q[0],
        k[0],
        entry["v"][0],
        gate[0],
        beta[0],
        cu,
        scale=128**-0.5,
        initial_state=entry["initial_state"],
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
        use_beta_sigmoid_in_kernel=False,
        safe_gate=False,
        plan_name="kda_hopper_cuda",
    )
    return output.unsqueeze(0), final_state


def benchmark(provider, entries, offsets, mode, args):
    prepared = None
    if mode == "kernel_entry":
        prepared = [prepare(provider, entry, offsets) for entry in entries]
    index = 0
    for _ in range(args.warmup):
        entry = entries[index % len(entries)]
        entry["v"].copy_(entry["v_original"])
        invoke(provider, entry, offsets, mode, None if prepared is None else prepared[index % len(entries)])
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
            invoke(provider, entry, offsets, mode, None if prepared is None else prepared[pool_index])
            ends[iteration].record()
            index += 1
        torch.cuda.synchronize()
        samples.extend(start.elapsed_time(end) for start, end in zip(starts, ends))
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


def error_metrics(actual, expected):
    difference = actual.float() - expected.float()
    return {
        "max_abs": difference.abs().max().item(),
        "rmse": difference.square().mean().sqrt().item(),
        "rmse_ratio": (
            difference.square().mean().sqrt()
            / (expected.float().square().mean().sqrt() + 1e-8)
        ).item(),
    }


def correctness(provider, entry, offsets):
    entry["v"].copy_(entry["v_original"])
    expected_output, expected_state = invoke("triton", entry, offsets, "full_adapter")
    expected_output = expected_output.detach().clone()
    expected_state = expected_state.detach().clone()
    entry["v"].copy_(entry["v_original"])
    output, state = invoke(provider, entry, offsets, "full_adapter")
    torch.cuda.synchronize()
    metrics = {
        "output": error_metrics(output, expected_output),
        "final_state": error_metrics(state, expected_state),
        "output_finite": bool(torch.isfinite(output).all().item()),
        "state_finite": bool(torch.isfinite(state).all().item()),
    }
    metrics["pass"] = (
        metrics["output_finite"]
        and metrics["state_finite"]
        and metrics["output"]["rmse_ratio"] < 0.08
        and metrics["final_state"]["rmse_ratio"] < 0.08
    )
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", required=True, choices=PROVIDERS)
    parser.add_argument("--tracks", default="ordinary,mixed,steep16,steep91")
    parser.add_argument("--modes", default="kernel_entry,full_adapter")
    parser.add_argument("--lengths", default="16,64,1024,4096,8192")
    parser.add_argument("--heads", type=int, default=16)
    parser.add_argument("--pool-size", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261205)
    parser.add_argument("--name", default=None)
    args = parser.parse_args()
    tracks = args.tracks.split(",")
    modes = args.modes.split(",")
    lengths = [int(value) for value in args.lengths.split(",")]
    if any(track not in ("ordinary", "mixed", "ill_conditioned", "steep16", "steep91") for track in tracks):
        raise ValueError("unknown track")
    if any(mode not in ("kernel_entry", "full_adapter") for mode in modes):
        raise ValueError("unknown mode")
    out = Path("validation") / "performance"
    out.mkdir(parents=True, exist_ok=True)
    name = args.name or f"{args.provider}-safe-performance"
    result = {
        "schema_version": 1,
        "provider": args.provider,
        "gpu": torch.cuda.get_device_name(0),
        "capability": torch.cuda.get_device_capability(0),
        "torch": torch.__version__,
        "revisions": REVISIONS,
        "config": vars(args),
        "mode_definitions": {
            "kernel_entry": "provider-native inputs prepared outside the timed region; public forward and workspace behavior included",
            "full_adapter": "Q/K normalization, gate activation, beta conversion and offset conversion included where required",
        },
        "correctness_reference": "production Triton wrapper with identical deterministic inputs; independent FP64 operator tests are recorded separately",
        "rows": [],
    }
    json_path = out / f"{name}.json"
    for length in lengths:
        for track in tracks:
            entries, offsets = make_pool(length, args.heads, args.pool_size, track, args.seed + length)
            check = correctness(args.provider, entries[0], offsets)
            if not check["pass"]:
                result["rows"].append({
                    "length": length,
                    "heads": args.heads,
                    "track": track,
                    "provider": args.provider,
                    "status": "correctness_failed",
                    "correctness_vs_triton": check,
                })
                json_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
                raise RuntimeError(f"correctness gate failed: {args.provider} length={length} track={track}")
            for mode in modes:
                for provider in ("triton", args.provider):
                    started = time.monotonic()
                    timing = benchmark(provider, entries, offsets, mode, args)
                    row = {
                        "length": length,
                        "heads": args.heads,
                        "track": track,
                        "mode": mode,
                        "provider": provider,
                        "revision": REVISIONS[provider],
                        **timing,
                        "wall_sec": time.monotonic() - started,
                    }
                    if provider == args.provider:
                        row["correctness_vs_triton"] = check
                    result["rows"].append(row)
                    json_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
                    print(json.dumps(row, ensure_ascii=False), flush=True)
            for mode in modes:
                triton_row = next(
                    row for row in result["rows"]
                    if row["length"] == length and row["track"] == track
                    and row["mode"] == mode and row["provider"] == "triton"
                )
                provider_row = next(
                    row for row in result["rows"]
                    if row["length"] == length and row["track"] == track
                    and row["mode"] == mode and row["provider"] == args.provider
                )
                provider_row["speedup_vs_triton"] = triton_row["mean_ms"] / provider_row["mean_ms"]
            json_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"json": str(json_path), "rows": len(result["rows"])}, indent=2))


if __name__ == "__main__":
    main()

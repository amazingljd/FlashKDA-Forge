import torch

from vllm.models.kimi_k3.nvidia.ops.third_party.kda import chunk_kda_with_fused_gate
from vllm.third_party.flash_linear_attention.ops.kda import l2norm_fwd


D = 128
TRITON_REVISION = "5df63a7203cdb9328d824a27b682e77c7b9928be"


def make_pool(length, heads, pool_size, track, seed):
    entries = []
    for index in range(pool_size):
        generator = torch.Generator().manual_seed(seed + 1009 * index)

        def tensor(shape, dtype=torch.bfloat16):
            return torch.randn(shape, generator=generator, dtype=torch.float32).to(dtype).cuda()

        q = tensor((1, length, heads, D))
        k = tensor((1, length, heads, D))
        if track == "ill_conditioned":
            q = (tensor((1, 1, heads, D)) + 0.01 * q).contiguous()
            k = (tensor((1, 1, heads, D)) + 0.01 * k).contiguous()
        v = tensor((1, length, heads, D))
        raw_g = tensor((1, length, heads, D))
        a_log = torch.rand((heads,), generator=generator, dtype=torch.float32).cuda()
        dt_bias = torch.rand((heads, D), generator=generator, dtype=torch.float32).cuda()
        if track.startswith("steep"):
            raw_g.fill_(float(track.removeprefix("steep")))
            a_log.zero_()
            dt_bias.zero_()
        elif track in ("mixed", "ill_conditioned"):
            raw_g[..., ::17] = 16
            raw_g[:, 1::16, :, 1::19] = 91
        entries.append({
            "q": q,
            "k": k,
            "v": v,
            "v_original": v.clone(),
            "raw_g": raw_g,
            "beta": tensor((1, length, heads)),
            "A_log": a_log,
            "dt_bias": dt_bias,
            "initial_state": tensor((1, heads, D, D), torch.float32) * 0.1,
            "final_state": torch.empty((1, heads, D, D), dtype=torch.float32, device="cuda"),
            "out": torch.empty_like(v),
        })
    return entries, {
        "cu32": torch.tensor([0, length], dtype=torch.int32, device="cuda"),
        "cu64": torch.tensor([0, length], dtype=torch.int64, device="cuda"),
    }


def prepare(provider, entry, offsets):
    q = entry["q"]
    k = entry["k"]
    if provider == "forge":
        q = l2norm_fwd(q.contiguous()).contiguous()
        k = l2norm_fwd(k.contiguous()).contiguous()
    cu = offsets["cu32"] if provider == "triton" else offsets["cu64"]
    return q, k, entry["raw_g"], entry["beta"], cu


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
            scale=D**-0.5,
            initial_state=entry["initial_state"],
            output_final_state=True,
            lower_bound=None,
            use_qk_l2norm_in_kernel=True,
            cu_seqlens=cu,
        )
    import flash_kda

    flash_kda.fwd_adapter(
        q.contiguous(),
        k.contiguous(),
        entry["v"].contiguous(),
        gate.contiguous(),
        beta.contiguous(),
        D**-0.5,
        entry["out"],
        A_log=entry["A_log"].contiguous(),
        dt_bias=entry["dt_bias"].contiguous(),
        lower_bound=None,
        initial_state=entry["initial_state"].contiguous(),
        final_state=entry["final_state"],
        cu_seqlens=cu,
        workspace=entry.get("workspace"),
        qk_normalized=mode == "kernel_entry",
    )
    return entry["out"], entry["final_state"]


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

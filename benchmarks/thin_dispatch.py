import torch

import flash_kda
from vllm.models.kimi_k3.nvidia.ops.third_party.kda import chunk_kda_with_fused_gate


D = 128
_CALLS = {"forge": 0, "triton_graph_capture": 0}


def call_counts():
    return dict(_CALLS)


def forward(entry, offsets):
    if torch.cuda.is_current_stream_capturing():
        output, state = chunk_kda_with_fused_gate(
            q=entry["q"],
            k=entry["k"],
            v=entry["v"],
            raw_g=entry["raw_g"],
            raw_beta=entry["beta"],
            A_log=entry["A_log"],
            g_bias=entry["dt_bias"],
            scale=D**-0.5,
            initial_state=entry["initial_state"],
            output_final_state=True,
            lower_bound=None,
            use_qk_l2norm_in_kernel=True,
            cu_seqlens=offsets["cu32"],
        )
        entry["out"].copy_(output)
        entry["final_state"].copy_(state)
        _CALLS["triton_graph_capture"] += 1
        return entry["out"], entry["final_state"]
    flash_kda.fwd_adapter(
        entry["q"].contiguous(),
        entry["k"].contiguous(),
        entry["v"].contiguous(),
        entry["raw_g"].contiguous(),
        entry["beta"].contiguous(),
        D**-0.5,
        entry["out"],
        A_log=entry["A_log"].contiguous(),
        dt_bias=entry["dt_bias"].contiguous(),
        lower_bound=None,
        initial_state=entry["initial_state"].contiguous(),
        final_state=entry["final_state"],
        cu_seqlens=offsets["cu64"],
        workspace=entry.get("workspace"),
    )
    _CALLS["forge"] += 1
    return entry["out"], entry["final_state"]

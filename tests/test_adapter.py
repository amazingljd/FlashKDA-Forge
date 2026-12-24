import pytest
import torch

import flash_kda


def test_fwd_adapter_forwards_contract(monkeypatch):
    captured = []
    monkeypatch.setattr(flash_kda, "_fwd_adapter_raw", lambda *args: captured.append(args))
    q = torch.zeros(1, 16, 1, 128, dtype=torch.bfloat16)
    k = torch.zeros_like(q)
    v = torch.zeros_like(q)
    g = torch.zeros_like(q)
    beta = torch.zeros(1, 16, 1, dtype=torch.bfloat16)
    out = torch.zeros_like(q)
    a_log = torch.zeros(1)
    dt_bias = torch.zeros(1, 128)
    workspace = torch.empty(1024, dtype=torch.uint8)
    flash_kda.fwd_adapter(
        q, k, v, g, beta, 1.0, out, a_log, dt_bias, None,
        workspace=workspace,
    )
    assert captured[0][7] is workspace
    assert captured[0][-1] is True
    flash_kda.fwd_adapter(
        q, k, v, g, beta, 1.0, out, a_log, dt_bias, -5.0,
        workspace=workspace, qk_normalized=True,
    )
    assert captured[1][-1] is False


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("lower_bound", [None, -5.0])
def test_fwd_adapter_raw_qk_matches_pre_normalized_entry(lower_bound):
    torch.manual_seed(20261205)
    q = torch.randn(1, 17, 2, 128, device="cuda", dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    g = torch.randn_like(q)
    beta = torch.randn(1, 17, 2, device="cuda", dtype=torch.bfloat16)
    a_log = torch.rand(2, device="cuda")
    dt_bias = torch.rand(2, 128, device="cuda")
    initial = torch.randn(1, 2, 128, 128, device="cuda") * 0.1
    final = torch.empty_like(initial)
    final_reference = torch.empty_like(initial)
    out = torch.empty_like(q)
    out_reference = torch.empty_like(q)

    def normalize(value):
        value = value.float()
        return (value * torch.rsqrt(value.square().sum(dim=-1, keepdim=True) + 1e-6)).bfloat16()

    flash_kda.fwd(
        normalize(q), normalize(k), v, g, beta, 128**-0.5, out_reference,
        A_log=a_log, dt_bias=dt_bias, lower_bound=lower_bound,
        initial_state=initial, final_state=final_reference,
    )
    workspace = flash_kda.allocate_workspace(17, 2, 1, q.device)
    flash_kda.fwd_adapter(
        q, k, v, g, beta, 128**-0.5, out,
        A_log=a_log, dt_bias=dt_bias, lower_bound=lower_bound,
        initial_state=initial, final_state=final, workspace=workspace,
    )
    torch.cuda.synchronize()
    torch.testing.assert_close(out, out_reference, rtol=0.02, atol=0.02)
    torch.testing.assert_close(final, final_reference, rtol=0.02, atol=0.02)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_fwd_adapter_native_cuda_graph_replays_exactly():
    torch.manual_seed(20261207)
    length = 64
    heads = 16
    q = torch.randn(1, length, heads, 128, device="cuda", dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    g = torch.randn_like(q)
    beta = torch.randn(1, length, heads, device="cuda", dtype=torch.bfloat16)
    a_log = torch.rand(heads, device="cuda", dtype=torch.float32)
    dt_bias = torch.rand(heads, 128, device="cuda", dtype=torch.float32)
    initial = 0.1 * torch.randn(1, heads, 128, 128, device="cuda")
    final = torch.empty_like(initial)
    out = torch.empty_like(q)
    cu_seqlens = torch.tensor([0, length], device="cuda", dtype=torch.int64)
    workspace = flash_kda.allocate_workspace(length, heads, 1, q.device)

    def forward():
        flash_kda.fwd_adapter(
            q, k, v, g, beta, 128**-0.5, out,
            A_log=a_log, dt_bias=dt_bias, lower_bound=None,
            initial_state=initial, final_state=final,
            cu_seqlens=cu_seqlens, workspace=workspace,
        )

    warmup = torch.cuda.Stream()
    warmup.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warmup):
        for _ in range(3):
            forward()
    torch.cuda.current_stream().wait_stream(warmup)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        forward()
    torch.cuda.synchronize()
    expected_out = out.clone()
    expected_state = final.clone()

    for _ in range(2):
        out.zero_()
        final.zero_()
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(out, expected_out, rtol=0, atol=0)
        torch.testing.assert_close(final, expected_state, rtol=0, atol=0)

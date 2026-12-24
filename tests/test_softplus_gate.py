# Copyright 2026 INT21 AI
# SPDX-License-Identifier: MIT

import os
from itertools import accumulate

import pytest
import torch
import torch.nn.functional as F

import flash_kda


D = 128


def _softplus_ref(q, k, v, raw_g, raw_beta, A_log, dt_bias, scale, initial, cu_seqlens):
    out = torch.empty_like(v, dtype=torch.float32)
    state = initial.float().clone()
    lengths = cu_seqlens[1:] - cu_seqlens[:-1]
    for seq_idx, length in enumerate(lengths.tolist()):
        bos = int(cu_seqlens[seq_idx].item())
        for t0 in range(0, length, 16):
            n = min(16, length - t0)
            sl = slice(bos + t0, bos + t0 + n)
            for h in range(q.shape[2]):
                gate = -A_log[h].exp() * F.softplus(
                    raw_g[0, sl, h].float() + dt_bias[h]
                )
                G = gate.cumsum(dim=0)
                q_tile = q[0, sl, h].float()
                k_tile = k[0, sl, h].float()
                v_tile = v[0, sl, h].float()
                beta = torch.sigmoid(raw_beta[0, sl, h].float())
                qd = (q_tile * G.exp()).bfloat16().float() * scale
                kd = (k_tile * G.exp()).bfloat16().float()

                pair_delta = G.unsqueeze(1) - G.unsqueeze(0)
                lower = torch.ones(n, n, dtype=torch.bool, device=q.device).tril()
                strictly_lower = lower & ~torch.eye(n, dtype=torch.bool, device=q.device)
                l_decay = pair_delta.masked_fill(
                    ~strictly_lower.unsqueeze(-1), -float("inf")
                ).exp()
                m_decay = pair_delta.masked_fill(
                    ~lower.unsqueeze(-1), -float("inf")
                ).exp()
                L = torch.einsum("id,jd,ijd->ij", k_tile, k_tile, l_decay)
                L = L * beta.unsqueeze(1)
                M = torch.einsum("id,jd,ijd->ij", q_tile, k_tile, m_decay) * scale

                state_h = state[seq_idx, h]
                rhs = (v_tile - kd @ state_h.T) * beta.unsqueeze(1)
                U = torch.linalg.solve(torch.eye(n, device=q.device) - L, rhs)
                out[0, sl, h] = qd @ state_h.T + M @ U
                kr = k_tile * (G[-1:].clone() - G).exp()
                state_h = state_h * G[-1].exp().unsqueeze(0) + U.T @ kr
                state[seq_idx, h] = state_h.bfloat16().float()
    return out, state


def _run_softplus(magnitude, seq_lens, backend="auto", explicit_wrapper=True):
    torch.manual_seed(20261205)
    total = sum(seq_lens)
    h = 1
    q = F.normalize(
        torch.randn(1, total, h, D, device="cuda"), dim=-1
    ).bfloat16()
    k = F.normalize(
        torch.randn(1, total, h, D, device="cuda"), dim=-1
    ).bfloat16()
    v = torch.randn(1, total, h, D, dtype=torch.bfloat16, device="cuda")
    raw_g = torch.full_like(q, magnitude)
    raw_beta = torch.zeros(1, total, h, dtype=torch.bfloat16, device="cuda")
    A_log = torch.zeros(h, dtype=torch.float32, device="cuda")
    dt_bias = torch.zeros(h, D, dtype=torch.float32, device="cuda")
    initial = torch.zeros(len(seq_lens), h, D, D, dtype=torch.float32, device="cuda")
    final = torch.zeros_like(initial)
    out = torch.zeros_like(v)
    cu = torch.tensor(
        [0] + list(accumulate(seq_lens)),
        dtype=torch.int64,
        device="cuda",
    )
    old_backend = os.environ.get("FLASHKDA_BACKEND")
    try:
        os.environ["FLASHKDA_BACKEND"] = backend
        if explicit_wrapper:
            flash_kda.fwd_softplus(
                q, k, v, raw_g, raw_beta, D**-0.5, out,
                A_log=A_log, dt_bias=dt_bias,
                initial_state=initial, final_state=final, cu_seqlens=cu,
            )
        else:
            flash_kda.fwd(
                q, k, v, raw_g, raw_beta, D**-0.5, out,
                A_log=A_log, dt_bias=dt_bias, lower_bound=None,
                initial_state=initial, final_state=final, cu_seqlens=cu,
            )
    finally:
        if old_backend is None:
            os.environ.pop("FLASHKDA_BACKEND", None)
        else:
            os.environ["FLASHKDA_BACKEND"] = old_backend
    torch.cuda.synchronize()
    expected, expected_state = _softplus_ref(
        q, k, v, raw_g, raw_beta, A_log, dt_bias, D**-0.5, initial, cu
    )
    assert torch.isfinite(out).all()
    assert torch.isfinite(final).all()
    torch.testing.assert_close(out.float(), expected, rtol=0.08, atol=0.08)
    torch.testing.assert_close(final, expected_state, rtol=0.08, atol=0.08)


def test_softplus_none_is_forwarded_to_native(monkeypatch):
    captured = []
    monkeypatch.setattr(flash_kda, "_fwd_select_raw", lambda *args: captured.append(args))
    args = [object() for _ in range(7)]
    flash_kda._call_backend(
        "notma", *args[:5], 1.0, args[5], args[6],
        args[0], args[1], None, None, None, None, 1, 16,
    )
    assert captured[0][10] is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize(
    "magnitude,seq_lens",
    [
        (5.0, [16]),
        (16.0, [1]),
        (16.0, [4]),
        (16.0, [8]),
        (16.0, [16]),
        (91.0, [1]),
        (16.0, [64]),
        (91.0, [64]),
    ],
)
def test_softplus_steep_gate_matches_stable_reference(magnitude, seq_lens):
    _run_softplus(magnitude, seq_lens)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_softplus_none_entry_point_and_notma_layout():
    _run_softplus(91.0, [1], backend="notma", explicit_wrapper=False)
    _run_softplus(16.0, [8], backend="notma")

import torch

import flash_kda


D = 128
H = 16
T = 32

torch.manual_seed(20261207)
q = torch.randn(1, T, H, D, device="cuda", dtype=torch.bfloat16)
k = torch.randn_like(q)
v = torch.randn_like(q)
raw_g = torch.randn_like(q)
raw_beta = torch.randn(1, T, H, device="cuda", dtype=torch.bfloat16)
a_log = torch.rand(H, device="cuda", dtype=torch.float32)
dt_bias = torch.rand(H, D, device="cuda", dtype=torch.float32)
initial = 0.1 * torch.randn(1, H, D, D, device="cuda", dtype=torch.float32)
final = torch.empty_like(initial)
out = torch.empty_like(q)
cu_seqlens = torch.tensor([0, T], device="cuda", dtype=torch.int64)
workspace = flash_kda.allocate_workspace(T, H, 1, q.device)

flash_kda.fwd_adapter(
    q, k, v, raw_g, raw_beta, D**-0.5, out,
    A_log=a_log, dt_bias=dt_bias, lower_bound=None,
    initial_state=initial, final_state=final,
    cu_seqlens=cu_seqlens, workspace=workspace,
)
torch.cuda.synchronize()
assert torch.isfinite(out).all()
assert torch.isfinite(final).all()
print({"output_shape": list(out.shape), "state_shape": list(final.shape)})

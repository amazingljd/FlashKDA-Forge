# FlashKDA-Forge

FlashKDA-Forge is an independent, experimental CUDA/PTX implementation of the
Kimi Delta Attention (KDA) forward operator for NVIDIA Hopper `sm_90a`. It
freezes the V11 implementation for source-level reproduction and review.

**This is not an official Moonshot AI or NVIDIA project. It is not upstream
FlashKDA, and no endorsement is implied.** The distribution name is
`flashkda-forge`; the preferred integration namespace is `flashkda_forge`, while
`flash_kda` remains a compatibility alias.

## Status and scope

- Forward only; no autograd or backward implementation.
- BF16 Q/K/V/gate/beta/output with head dimension 128; FP32 `A_log`/`dt_bias`.
- Fixed and packed variable-length inputs; optional BF16/FP32 recurrent state.
- `fwd_adapter` accepts raw Q/K and performs in-kernel L2 normalization.
- The V11-specific optimization targets one aligned H16 softplus sequence with
  FP32 input and output state. Other cases retain the inherited general paths.
- Only the documented H100/CUDA 13.0/PyTorch 2.13 environment has been used in
  this workspace. Other GPUs, architectures, dtypes, and versions are not
  claimed to work.
- This is not yet a production vLLM backend. Native CUDA Graph capture/replay has a
  regression test and requires compatible warmed-up TMA descriptors and stable
  workspace/address lifetimes. The staging Triton fallback remains available for
  unsupported integration cases. See `docs/PRODUCTION_VALIDATION.md` and the
  thin-integration RFC.

Historical V11 evidence, not a fresh performance promise:

| Measurement | Result |
| --- | ---: |
| H16 ordinary, T=8192, full adapter, mean | 0.659951 ms |
| H16 steep16, T=8192, full adapter, mean | 0.862972 ms |
| H16 steep91, T=8192, full adapter, mean | 0.850341 ms |
| Kimi P16 client TTFT speedup of means vs Triton | 1.044603x |
| Kimi P16 server TTFT speedup of means vs Triton | 1.045460x |
| Paired TTFT wins | 10/10 client and 10/10 server |

The P16 experiment used TP2, APC off, 16,384 input tokens, 128 output tokens,
two rounds and five scored requests per process. Token IDs matched the Triton
reference in all ten pairs. These are descriptive results, not significance
claims. See [`evidence/v11/fair-e2e.json`](evidence/v11/fair-e2e.json) and the
corresponding manifest. Do not mix these V11 numbers with older variants.

## Build from source

Requirements: a Hopper GPU for execution, CUDA toolkit with `nvcc` and the CUDA
development headers, a compiler, Python, PyTorch, setuptools, and wheel. The frozen build
used Python 3.12.3, PyTorch 2.13.0+cu130, CUDA 13.0.88 and setuptools 80.10.2. The
extension is built only for `sm_90a`. If a container splits PyTorch's CUDA headers from
the toolkit, add the real header directory to `CPATH`; the historical build's
header requirements are recorded in `freeze/build-environment.json` without
distributing a workspace-specific path.

Use an isolated environment. The `flash_kda` import name intentionally matches
the compatibility API and can conflict with upstream FlashKDA or KDA-H100.

```bash
python -m pip install --no-build-isolation -e .
```

Or build without installing:

```bash
NVCC_THREADS=4 python setup.py build_ext \
  --build-lib build/lib --build-temp build/temp
PYTHONPATH="$PWD:$PWD/build/lib${PYTHONPATH:+:$PYTHONPATH}" python examples/minimal.py
```

The original extension SHA256 is recorded in
[`freeze/build-environment.json`](freeze/build-environment.json). Binaries are
not shipped; source builds are authoritative, and a rebuilt binary need not be
bit-identical because embedded paths and toolchain details can differ.

## Tests and reproduction

Self-contained tests use a local numerical oracle:

```bash
python -m pytest tests/test_fwd_smoke.py tests/test_adapter.py \
  tests/test_softplus_gate.py -q
python -m pytest tests/test_fwd_matrix.py -q
```

The full matrix is computationally expensive. Historical V11 evidence records
248 passing tests in 1067.50 seconds. The integrated source, including the native
CUDA Graph regression, passed all 249 tests in 1072.02 seconds before public
packaging. `tests/test_adapter.py` covers native CUDA Graph capture followed by
two exact replays; capture requires the warmed-up workspace and stable addresses
used by the test. Results and limitations are summarized in
`docs/PRODUCTION_VALIDATION.md`.

The V11 operator benchmark requires the pinned vLLM source tree for its Triton
reference and L2-normalization helper. Sanitized historical copies are under
`evidence/v11/` for audit; numerical logic is unchanged, while import names and
local output paths are portable. Use `benchmarks/reproduce_v11.py` for new runs.

```bash
PYTHONPATH="$PWD:$PWD/build/lib:$PWD/benchmarks:/path/to/vllm" \
python benchmarks/reproduce_v11.py \
  --suite forge --lengths 8192 --tracks ordinary,steep16,steep91 \
  --modes full_adapter --output validation/performance.json
```

For portable operator checks, see
[`validation/run_phase1.py`](validation/run_phase1.py) and
[`docs/PRODUCTION_VALIDATION.md`](docs/PRODUCTION_VALIDATION.md). Historical
staging service results are summarized there; the service runner, overlay and
raw logs are not part of this source release.

## API example

```python
flash_kda.fwd_adapter(
    q, k, v, raw_g, raw_beta, scale, out,
    A_log=A_log, dt_bias=dt_bias, lower_bound=None,
    initial_state=initial_state, final_state=final_state,
    cu_seqlens=cu_seqlens, workspace=None, qk_normalized=False,
)
```

A caller-provided uint8 workspace must be at least
`get_workspace_size(B*T, H, N)` bytes on Q's device. Reuse is valid only for
non-overlapping calls on the same CUDA stream; concurrent streams need distinct
workspaces. No hidden workspace cache or CUDA Graph replay is implemented by
the Python wrapper.

A known numerical limitation remains: FP32 prefix sums can cancel a small gate
following a very large one. The stable pairwise path does not eliminate that
cancellation. The historical reproduction is in
`evidence/v11/split-ragged-correctness.json`.

## Provenance and license

MIT License; see [`LICENSE`](LICENSE), [`NOTICE`](NOTICE) and [`licenses/`](licenses).
The implementation is derived from KDA-H100 and exposes a FlashKDA-compatible
contract. The exact source hashes, upstream revisions and evidence index are in
[`freeze/manifest.json`](freeze/manifest.json) and
[`docs/开源准备与生产验证复盘.md`](docs/开源准备与生产验证复盘.md).

This public release is an experimental source snapshot, not a production certification. The remaining production gates are listed in `docs/PRODUCTION_VALIDATION.md`. A configurable vLLM backend and upstream integration remain future work.

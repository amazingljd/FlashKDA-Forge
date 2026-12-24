import argparse
import hashlib
import json
import os
from datetime import datetime
from pathlib import Path

import torch

import flash_kda
import flashkda_C


D = 128


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--tensors", required=True)
    parser.add_argument("--length", type=int, default=1024)
    parser.add_argument("--debug-dump")
    args = parser.parse_args()
    output = Path(args.output)
    tensors = Path(args.tensors)
    output.parent.mkdir(parents=True, exist_ok=True)
    extension = Path(flashkda_C.__file__)
    result = {
        "project": "FlashKDA-Forge",
        "case": "CUDA Graph capture and replay with preallocated workspace",
        "length": args.length,
        "heads": 16,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "extension_path": str(extension),
        "extension_sha256": hashlib.sha256(extension.read_bytes()).hexdigest(),
        "started_at": datetime.now().astimezone().isoformat(),
        "status": "running",
    }
    try:
        torch.manual_seed(20261207)
        q = torch.randn(1, args.length, 16, D, device="cuda", dtype=torch.bfloat16)
        k = torch.randn_like(q)
        v = torch.randn_like(q)
        raw_g = torch.randn_like(q)
        raw_beta = torch.randn(1, args.length, 16, device="cuda", dtype=torch.bfloat16)
        a_log = torch.rand(16, device="cuda", dtype=torch.float32)
        dt_bias = torch.rand(16, D, device="cuda", dtype=torch.float32)
        initial = 0.1 * torch.randn(1, 16, D, D, device="cuda", dtype=torch.float32)
        final = torch.empty_like(initial)
        out = torch.empty_like(q)
        cu = torch.tensor([0, args.length], device="cuda", dtype=torch.int64)
        workspace = flash_kda.allocate_workspace(args.length, 16, 1, q.device)
        torch.save({
            "q": q.cpu(), "k": k.cpu(), "v": v.cpu(), "raw_g": raw_g.cpu(),
            "raw_beta": raw_beta.cpu(), "A_log": a_log.cpu(), "dt_bias": dt_bias.cpu(),
            "initial_state": initial.cpu(), "cu_seqlens": cu.cpu(),
            "scale": D**-0.5, "lower_bound": None,
        }, tensors)
        result["tensors"] = str(tensors)
        result["tensors_sha256"] = hashlib.sha256(tensors.read_bytes()).hexdigest()

        def forward():
            flash_kda.fwd_adapter(
                q, k, v, raw_g, raw_beta, D**-0.5, out,
                A_log=a_log, dt_bias=dt_bias, lower_bound=None,
                initial_state=initial, final_state=final,
                cu_seqlens=cu, workspace=workspace,
            )

        warmup = torch.cuda.Stream()
        warmup.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warmup):
            for _ in range(3):
                forward()
        torch.cuda.current_stream().wait_stream(warmup)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        if args.debug_dump:
            graph.enable_debug_mode()
        with torch.cuda.graph(graph):
            forward()
        if args.debug_dump:
            graph.debug_dump(args.debug_dump)
        graph.replay()
        torch.cuda.synchronize()
        result["status"] = "passed"
    except Exception as error:
        result["status"] = "failed"
        result["error"] = {"type": type(error).__name__, "message": str(error)}
        result["finished_at"] = datetime.now().astimezone().isoformat()
        output.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result), flush=True)
        return 1
    result["finished_at"] = datetime.now().astimezone().isoformat()
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

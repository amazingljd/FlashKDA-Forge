import argparse
import hashlib
import json
import os
import time
from datetime import datetime
from pathlib import Path

import torch

import flash_kda
import flashkda_C
import thin_dispatch
from kda_reference import error_metrics, invoke, make_pool


D = 128
THIN_GRAPH_FALLBACK = False


def metrics(output, state, expected_output, expected_state):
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
    return result


def reference(entry, offsets):
    entry["v"].copy_(entry["v_original"])
    output, state = invoke("triton", entry, offsets, "full_adapter")
    torch.cuda.synchronize()
    return output.detach().clone(), state.detach().clone()


def candidate(entry, offsets):
    entry["v"].copy_(entry["v_original"])
    if THIN_GRAPH_FALLBACK:
        return thin_dispatch.forward(entry, offsets)
    output, state = invoke("forge", entry, offsets, "full_adapter")
    return output, state


def runtime_metadata():
    extension = Path(flashkda_C.__file__)
    return {
        "project": "FlashKDA-Forge",
        "scope": "operator-level validation; not a vLLM service or APC validation",
        "flash_kda_path": flash_kda.__file__,
        "extension_path": str(extension),
        "extension_sha256": hashlib.sha256(extension.read_bytes()).hexdigest(),
        "torch": torch.__version__,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "cache_paths": {
            key: os.environ.get(key)
            for key in ("VLLM_CACHE_ROOT", "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR")
        },
        "persistent_cache_hit_status": "unobserved",
        "vllm_compilation_mode": None,
        "compilation_mode_source": "not_applicable_no_vllm_engine",
        "compilation_sec": None,
        "profiler": False,
    }


def save_repro(path, entry, offsets, metadata):
    names = ("q", "k", "v_original", "raw_g", "beta", "A_log", "dt_bias", "initial_state")
    torch.save({
        **metadata,
        "scale": D**-0.5,
        "lower_bound": None,
        "cu_seqlens": offsets["cu64"].detach().cpu(),
        **{name: entry[name].detach().cpu() for name in names},
    }, path)


def ragged_entry(seq_lens, seed):
    total = sum(seq_lens)
    entries, _ = make_pool(total, 16, 1, "mixed", seed)
    entry = entries[0]
    entry["initial_state"] = 0.1 * torch.randn(
        len(seq_lens), 16, D, D, dtype=torch.float32, device="cuda"
    )
    entry["final_state"] = torch.empty_like(entry["initial_state"])
    offsets_host = [0]
    for length in seq_lens:
        offsets_host.append(offsets_host[-1] + length)
    cu64 = torch.tensor(offsets_host, dtype=torch.int64, device="cuda")
    return entry, {"cu64": cu64, "cu32": cu64.int()}


def dual_rank_worker(rank, output_dir):
    torch.cuda.set_device(rank)
    entries, offsets = make_pool(1024, 16, 1, "ordinary", 20261207 + rank)
    entry = entries[0]
    started = time.monotonic()
    expected_output, expected_state = reference(entry, offsets)
    output, state = candidate(entry, offsets)
    torch.cuda.synchronize()
    row = {
        **runtime_metadata(),
        "rank": rank,
        "local_device": rank,
        "device": torch.cuda.get_device_name(rank),
        "length": 1024,
        "wall_sec": time.monotonic() - started,
        **metrics(output, state, expected_output, expected_state),
    }
    path = Path(output_dir) / f"dual-rank-{rank}.json"
    path.write_text(json.dumps(row, indent=2) + "\n")
    if not row["pass"]:
        raise RuntimeError(f"rank {rank} failed")


def run_dual_rank(output):
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.multiprocessing.spawn(
        dual_rank_worker,
        args=(str(output.parent),),
        nprocs=2,
        join=True,
    )
    rows = [json.loads((output.parent / f"dual-rank-{rank}.json").read_text()) for rank in (0, 1)]
    result = {
        "scope": "two independent operator processes on two GPUs; not TP2 service validation",
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "rows": rows,
        "pass": all(row["pass"] for row in rows),
    }
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"pass": result["pass"], "ranks": len(rows), "json": str(output)}), flush=True)
    return 0 if result["pass"] else 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="validation/phase1/operator.json")
    parser.add_argument("--lengths", default="16,17,31,1024,4096,8192,16384,32767,32768")
    parser.add_argument("--dual-rank", action="store_true")
    parser.add_argument("--thin-graph-fallback", action="store_true")
    args = parser.parse_args()
    if args.thin_graph_fallback:
        global THIN_GRAPH_FALLBACK
        THIN_GRAPH_FALLBACK = True
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if args.dual_rank:
        return run_dual_rank(output)

    result = {
        **runtime_metadata(),
        "device": torch.cuda.get_device_name(0),
        "started_at": datetime.now().astimezone().isoformat(),
        "status": "running",
        "thin_graph_fallback": THIN_GRAPH_FALLBACK,
        "rows": [],
    }

    def record(row):
        result["rows"].append(row)
        output.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(row), flush=True)
        if not row.get("pass", False):
            raise RuntimeError(f"validation failed: {row['name']}")

    try:
        for index, length in enumerate(int(value) for value in args.lengths.split(",")):
            entries, offsets = make_pool(length, 16, 1, "ordinary", 20261207 + index)
            entry = entries[0]
            started = time.monotonic()
            expected_output, expected_state = reference(entry, offsets)
            output_value, state = candidate(entry, offsets)
            torch.cuda.synchronize()
            record({
                "name": "fixed_or_single_varlen",
                "length": length,
                "aligned_16": length % 16 == 0,
                "heads": 16,
                "wall_sec": time.monotonic() - started,
                **metrics(output_value, state, expected_output, expected_state),
            })
            del entries, expected_output, expected_state
            torch.cuda.empty_cache()

        for index, seq_lens in enumerate((
            [1, 8, 9, 16, 17, 32],
            [17, 33, 65, 127, 255, 511],
            [1300, 547, 2048, 963, 271, 3063],
        )):
            entry, offsets = ragged_entry(seq_lens, 20261307 + index)
            started = time.monotonic()
            expected_output, expected_state = reference(entry, offsets)
            output_value, state = candidate(entry, offsets)
            torch.cuda.synchronize()
            record({
                "name": "ragged_varlen",
                "seq_lens": seq_lens,
                "heads": 16,
                "wall_sec": time.monotonic() - started,
                **metrics(output_value, state, expected_output, expected_state),
            })
            del entry, expected_output, expected_state
            torch.cuda.empty_cache()

        entries, offsets = make_pool(1024, 16, 1, "ordinary", 20261407)
        entry = entries[0]
        entry["workspace"] = flash_kda.allocate_workspace(1024, 16, 1, entry["q"].device)
        started = time.monotonic()
        expected_output, expected_state = reference(entry, offsets)
        first_output, first_state = candidate(entry, offsets)
        first_output = first_output.clone()
        first_state = first_state.clone()
        second_output, second_state = candidate(entry, offsets)
        torch.cuda.synchronize()
        row = {
            "name": "workspace_reuse_same_stream",
            "length": 1024,
            "workspace_bytes": entry["workspace"].numel(),
            "repeat_exact": bool(torch.equal(first_output, second_output) and torch.equal(first_state, second_state)),
            "wall_sec": time.monotonic() - started,
            **metrics(second_output, second_state, expected_output, expected_state),
        }
        row["pass"] = row["pass"] and row["repeat_exact"]
        record(row)

        concurrent = []
        for index in range(2):
            entries_i, offsets_i = make_pool(1024, 16, 1, "mixed", 20261507 + index)
            entry_i = entries_i[0]
            entry_i["workspace"] = flash_kda.allocate_workspace(1024, 16, 1, entry_i["q"].device)
            expected_i = reference(entry_i, offsets_i)
            concurrent.append((entry_i, offsets_i, expected_i))
        started = time.monotonic()
        streams = [torch.cuda.Stream() for _ in concurrent]
        for (entry_i, offsets_i, _), stream in zip(concurrent, streams):
            with torch.cuda.stream(stream):
                candidate(entry_i, offsets_i)
        for stream in streams:
            torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        for index, (entry_i, _, expected_i) in enumerate(concurrent):
            row = {
                "name": "two_stream_requests_independent_workspaces",
                "request": index,
                "wall_sec": time.monotonic() - started,
                **metrics(entry_i["out"], entry_i["final_state"], *expected_i),
            }
            record(row)

        entries, offsets = make_pool(1024, 16, 1, "ordinary", 20261607)
        entry = entries[0]
        entry["workspace"] = flash_kda.allocate_workspace(1024, 16, 1, entry["q"].device)
        expected_output, expected_state = reference(entry, offsets)
        warmup_stream = torch.cuda.Stream()
        warmup_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warmup_stream):
            for _ in range(3):
                candidate(entry, offsets)
        torch.cuda.current_stream().wait_stream(warmup_stream)
        torch.cuda.synchronize()
        started = time.monotonic()
        graph_calls_before = thin_dispatch.call_counts()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            candidate(entry, offsets)
        graph_calls_after = thin_dispatch.call_counts()
        graph.replay()
        first_output = entry["out"].clone()
        first_state = entry["final_state"].clone()
        graph.replay()
        torch.cuda.synchronize()
        row = {
            "name": "cuda_graph_capture_and_two_replays",
            "length": 1024,
            "repeat_exact": bool(torch.equal(first_output, entry["out"]) and torch.equal(first_state, entry["final_state"])),
            "graph_calls_before": graph_calls_before,
            "graph_calls_after": graph_calls_after,
            "fallback_observed": graph_calls_after["triton_graph_capture"] == graph_calls_before["triton_graph_capture"] + 1,
            "wall_sec": time.monotonic() - started,
            **metrics(entry["out"], entry["final_state"], expected_output, expected_state),
        }
        row["pass"] = row["pass"] and row["repeat_exact"]
        if THIN_GRAPH_FALLBACK:
            row["pass"] = row["pass"] and row["fallback_observed"]
        record(row)
        result["status"] = "passed"
    except Exception as error:
        result["status"] = "failed"
        result["error"] = {"type": type(error).__name__, "message": str(error)}
        if "entry" in locals() and "offsets" in locals():
            repro = output.parent / "phase1-repro.pt"
            save_repro(repro, entry, offsets, {"error": result["error"]})
            result["error"]["repro"] = str(repro)
        output.write_text(json.dumps(result, indent=2) + "\n")
        raise
    finally:
        result["finished_at"] = datetime.now().astimezone().isoformat()
        output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "rows": len(result["rows"]), "json": str(output)}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

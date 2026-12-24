import argparse
import hashlib
import json
import os
from datetime import datetime
from pathlib import Path

import torch

import flash_kda
import flashkda_C
from kda_reference import make_pool
from run_phase1 import metrics, reference
from thin_dispatch import call_counts, forward


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    extension = Path(flashkda_C.__file__)
    result = {
        "project": "FlashKDA-Forge",
        "case": "thin CUDA Graph capture to Triton fallback",
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "extension_path": str(extension),
        "extension_sha256": hashlib.sha256(extension.read_bytes()).hexdigest(),
        "started_at": datetime.now().astimezone().isoformat(),
        "status": "running",
    }
    try:
        entries, offsets = make_pool(1024, 16, 1, "ordinary", 20261607)
        entry = entries[0]
        entry["workspace"] = flash_kda.allocate_workspace(1024, 16, 1, entry["q"].device)
        expected_output, expected_state = reference(entry, offsets)
        warmup = torch.cuda.Stream()
        warmup.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warmup):
            for _ in range(3):
                entry["v"].copy_(entry["v_original"])
                forward(entry, offsets)
        torch.cuda.current_stream().wait_stream(warmup)
        torch.cuda.synchronize()
        before_capture = call_counts()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            entry["v"].copy_(entry["v_original"])
            forward(entry, offsets)
        after_capture = call_counts()
        graph.replay()
        first_output = entry["out"].clone()
        first_state = entry["final_state"].clone()
        graph.replay()
        torch.cuda.synchronize()
        result.update({
            "before_capture": before_capture,
            "after_capture": after_capture,
            "fallback_observed": after_capture["triton_graph_capture"] == before_capture["triton_graph_capture"] + 1,
            "repeat_exact": bool(torch.equal(first_output, entry["out"]) and torch.equal(first_state, entry["final_state"])),
            **metrics(entry["out"], entry["final_state"], expected_output, expected_state),
        })
        result["pass"] = result["pass"] and result["fallback_observed"] and result["repeat_exact"]
        result["status"] = "passed" if result["pass"] else "failed"
    except Exception as error:
        result["status"] = "failed"
        result["error"] = {"type": type(error).__name__, "message": str(error)}
    result["finished_at"] = datetime.now().astimezone().isoformat()
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())

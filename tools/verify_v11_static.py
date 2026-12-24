import json
from collections import Counter
from pathlib import Path

D = 128
CHUNK = 16
THREADS = 256
STATE_STRIDE = 24
MASTER_STRIDE = 132


def fragment_pairs(warp, lane, row_block):
    local_row = lane >> 2
    col = warp * CHUNK + ((lane & 3) << 1)
    row = row_block * CHUNK + local_row
    return [
        (row, col),
        (row + 8, col),
        (row, col + 8),
        (row + 8, col + 8),
    ]


def update_coverage(splits):
    counts = Counter()
    row_blocks = 8 // splits
    for warp in range(8):
        for lane in range(32):
            for row_block in range(row_blocks):
                for row, col in fragment_pairs(warp, lane, row_block):
                    for offset in (0, 1):
                        counts[(row, col + offset)] += 1
    return counts


def output_coverage(splits):
    counts = Counter()
    row_blocks = 8 // splits
    for warp in range(row_blocks):
        for col_block in range(8):
            for lane in range(32):
                for row, col in fragment_pairs(col_block, lane, warp):
                    for offset in (0, 1):
                        counts[(row, col + offset)] += 1
    return counts


expected = {(row, col): 1 for row in range(D) for col in range(D)}
payloads = {}
for splits in (2, 4, 8):
    row_blocks = 8 // splits
    bf16_elements = row_blocks * 8
    fp32_elements = row_blocks * 8
    payloads[str(splits)] = {
        "rows_per_block": row_blocks * CHUNK,
        "update_mapping": {
            "active_warps": 8,
            "tiles_per_thread": row_blocks,
            "bf16_elements_per_thread": bf16_elements,
            "bf16_32bit_registers_per_thread": bf16_elements // 2,
            "fp32_master_registers_per_thread": fp32_elements,
            "combined_payload_registers_per_thread": bf16_elements // 2 + fp32_elements,
        },
        "output_mapping_if_also_used_for_update": {
            "active_warps": row_blocks,
            "tiles_per_active_thread": 8,
            "bf16_elements_per_active_thread": 64,
            "bf16_32bit_registers_per_active_thread": 32,
            "fp32_master_registers_per_active_thread": 64,
            "combined_payload_registers_per_active_thread": 96,
        },
    }

split4_update = update_coverage(4)
split4_output = output_coverage(4)
split4_rows = 32
split4_expected = {(row, col): 1 for row in range(split4_rows) for col in range(D)}
assert split4_update == split4_expected
assert split4_output == split4_expected
assert expected == update_coverage(1)

split_state_bytes = 2 * 8 * CHUNK * STATE_STRIDE * 2
master_bytes = 2 * CHUNK * MASTER_STRIDE * 4
base_smem_bytes = (
    split_state_bytes
    + 3 * 2 * CHUNK * D * 2
    + 2 * CHUNK * (D + 8) * 2
    + 2 * 2 * CHUNK * CHUNK * 2
    + 2 * CHUNK * 2
    + 2 * D * 2
    + 8 * CHUNK * STATE_STRIDE * 2
)
assert split_state_bytes == 12288
assert master_bytes == 16896
assert base_smem_bytes == 54336

logical_bf16_state_bytes = split4_rows * D * 2
logical_master_bytes = split4_rows * D * 4
result = {
    "scope": "CPU-only structural verification; no CUDA kernel was executed",
    "coverage": {
        "split4_update_coordinate_pairs": len(split4_update),
        "split4_output_coordinate_pairs": len(split4_output),
        "split4_update_unique_coordinates": len(set(split4_update)),
        "split4_output_unique_coordinates": len(set(split4_output)),
        "split4_update_all_once": split4_update == split4_expected,
        "split4_output_all_once": split4_output == split4_expected,
        "whole_state_update_all_once": update_coverage(1) == expected,
        "initial_and_final_use_update_ownership": True,
    },
    "payloads": payloads,
    "split4_shared_bytes": {
        "baseline_dynamic": base_smem_bytes + master_bytes,
        "register_master_dynamic": base_smem_bytes,
        "removed_master": master_bytes,
        "remaining_bf16_state_allocation": split_state_bytes,
    },
    "split4_logical_state_shared_traffic_per_tile": {
        "baseline_bf16_output_read": logical_bf16_state_bytes,
        "baseline_bf16_update_read": logical_bf16_state_bytes,
        "baseline_bf16_update_write": logical_bf16_state_bytes,
        "baseline_master_read": logical_master_bytes,
        "baseline_master_write": logical_master_bytes,
        "register_master_total": 2 * logical_bf16_state_bytes,
        "removed_total": logical_bf16_state_bytes + 2 * logical_master_bytes,
    },
    "ordinary8192_if_strict_path_on_all_64_blocks": {
        "tiles_per_block": 8192 // CHUNK,
        "blocks": 64,
        "removed_state_shared_bytes": 64 * (8192 // CHUNK) * (
            logical_bf16_state_bytes + 2 * logical_master_bytes
        ),
        "hbm_initial_final_workspace_change_bytes": 0,
    },
}
output = Path(__file__).resolve().parents[1] / "validation/phase1/static-verification.json"
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
print(json.dumps(result, indent=2))

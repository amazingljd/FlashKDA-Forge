import argparse
import hashlib
import json
import re
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("build_log")
    parser.add_argument("extension")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    log_path = Path(args.build_log)
    extension = Path(args.extension)
    text = log_path.read_text(errors="replace")
    instances = []
    current = None
    for line in text.splitlines():
        match = re.search(r"Compiling entry function '([^']+)'", line)
        if match:
            current = {"mangled": match.group(1)}
            instances.append(current)
            continue
        if current is None:
            continue
        match = re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", line)
        if match:
            current.update(
                stack_bytes=int(match.group(1)),
                spill_store_bytes=int(match.group(2)),
                spill_load_bytes=int(match.group(3)),
            )
        match = re.search(r"Used (\d+) registers, used (\d+) barriers", line)
        if match:
            current.update(registers=int(match.group(1)), barriers=int(match.group(2)))
    strict = [row for row in instances if "recurrence_fixed_split_kernelILi4ELb1ELb1E" in row["mangled"]]
    assert len(strict) == 1, f"expected one V11 strict split4 instance, got {len(strict)}"
    row = strict[0]
    assert row["registers"] == 128
    assert row["stack_bytes"] == 0
    assert row["spill_store_bytes"] == 0
    assert row["spill_load_bytes"] == 0
    result = {
        "schema_version": 1,
        "build_log": str(log_path),
        "build_log_sha256": hashlib.sha256(log_path.read_bytes()).hexdigest(),
        "extension": str(extension),
        "extension_sha256": hashlib.sha256(extension.read_bytes()).hexdigest(),
        "extension_size_bytes": extension.stat().st_size,
        "ptxas_instance_count": len(instances),
        "strict_split4_register_master": row,
        "sass_verified": False,
        "pass": True,
    }
    output = Path(args.output)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

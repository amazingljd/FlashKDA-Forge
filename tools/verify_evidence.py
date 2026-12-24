import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence" / "v11"


def close(actual, expected):
    return math.isclose(actual, expected, rel_tol=0.0, abs_tol=1e-12)


def main():
    performance = json.loads((EVIDENCE / "performance.json").read_text())
    rows = {
        (row["length"], row["track"], row["mode"]): row
        for row in performance["rows"]
    }
    expected_means = {
        (8192, "ordinary", "full_adapter"): 0.6599505775504642,
        (8192, "steep16", "full_adapter"): 0.8629720899793837,
        (8192, "steep91", "full_adapter"): 0.8503406239880456,
    }
    for key, expected in expected_means.items():
        assert close(rows[key]["mean_ms"], expected)
        assert rows[key]["correctness_vs_triton"]["pass"]
        assert rows[key]["sample_count"] == 90
    assert performance["extension_sha256"] == "395b676065be5a3732af163629736ba7f2b24324c4242384ca19ca44b851fe27"

    fair = json.loads((EVIDENCE / "fair-e2e.json").read_text())
    assert fair["experiment"]["profiler"] is False
    assert fair["all_correctness_passed"] is True
    comparison = fair["comparisons"]["v11"]["metrics"]
    client = comparison["client_ttft_sec"]
    server = comparison["server_ttft_sec"]
    assert client["pairs"] == client["actual_wins"] == 10
    assert server["pairs"] == server["actual_wins"] == 10
    assert close(client["speedup_of_means_reference_over_actual"], 1.0446031106499682)
    assert close(server["speedup_of_means_reference_over_actual"], 1.0454599653324337)
    assert fair["backends"]["v11"]["all_token_ids_equal"] is True

    stress = json.loads((EVIDENCE / "main-v11-stress.json").read_text())
    assert stress["status"] == "passed"
    assert len(stress["rows"]) == 192
    assert all(row["pass"] for row in stress["rows"])

    combined = json.loads((EVIDENCE / "combined-correctness.json").read_text())
    assert combined["pass"] is True
    split = json.loads((EVIDENCE / "split-ragged-correctness.json").read_text())
    assert split["pass"] is True
    assert split["path"]["split4_observed"] is True
    cancellation = next(row for row in split["rows"] if row["name"] == "prefix_cancellation_known_limit")
    assert cancellation["limit_reproduced"] is True

    result = {
        "schema_version": 1,
        "verified_from_sanitized_release_json": True,
        "source_note": "Historical numerical fields are unchanged; local paths and device identifiers are redacted in the public evidence.",
        "performance_8192_ms": {key[1]: rows[key]["mean_ms"] for key in expected_means},
        "performance_sample_count_per_row": 90,
        "fair_p16": {
            "workload": fair["experiment"]["workload"],
            "client_ttft_speedup_of_means": client["speedup_of_means_reference_over_actual"],
            "server_ttft_speedup_of_means": server["speedup_of_means_reference_over_actual"],
            "client_paired_wins": f"{client['actual_wins']}/{client['pairs']}",
            "server_paired_wins": f"{server['actual_wins']}/{server['pairs']}",
            "all_token_ids_equal": fair["backends"]["v11"]["all_token_ids_equal"],
            "statistics": "descriptive only; no significance claim",
        },
        "stress": {"passed": len(stress["rows"]), "failed": 0},
        "split4_register_master_observed": True,
        "known_prefix_cancellation_limit_reproduced": True,
    }
    output = EVIDENCE / "verified-summary.json"
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

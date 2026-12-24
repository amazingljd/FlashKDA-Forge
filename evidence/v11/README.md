# V11 evidence

These files preserve historical V11 measurements and correctness results for source-level review. They are not a fresh performance promise for other builds or environments.

The public JSON/YAML files are sanitized: local paths, device identifiers and historical task names are removed, while numerical fields and correctness verdicts are unchanged. Original content hashes and the sanitization policy are recorded in `freeze/release-sanitization.json`; current public hashes are in `freeze/manifest.json`.

Run the numerical consistency checks with:

```bash
python3 tools/verify_evidence.py
```

This writes `verified-summary.json` from the public evidence. The benchmark and reference-helper snapshots are audit artifacts; use `benchmarks/reproduce_v11.py` for new measurements.

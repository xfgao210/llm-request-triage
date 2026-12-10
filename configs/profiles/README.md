# Simulator calibration profiles

`rtx5070_qwen05b.json` is the retained measured batch=1 RTX 5070 /
Qwen2.5-0.5B calibration used by the shared simulator and its regression tests.
It was relocated unchanged when the standalone contribution prototype was
removed. Its original fit diagnostics and measurement hashes are preserved.

The recorded measurement paths describe the historical calibration inputs,
not files required to load this profile from the current repository. The old
measurement tools and evidence remain recoverable from Git history.

This profile models one desktop GPU/backend at batch size 1. Concurrent batch
contention is an assumption; it is not a vLLM or GCP calibration.

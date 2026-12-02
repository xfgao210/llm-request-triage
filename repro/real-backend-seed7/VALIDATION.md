# What has been checked

- All 40 historical and final-study artifact files match their SHA-256 manifest.
- Both original best checkpoints load with the real-backend observation schema.
- The original saved summaries reproduce the published result table.
- Tests covering real admission, training, restoration, aggregation, queue reconstruction, and frozen evaluation pass
  against a local HTTP test backend. Frozen replay leaves checkpoint files
  unchanged and records zero learning updates. A modified plan is rejected.
- Compose YAML structure, Python syntax, and both shell scripts were checked.
- The result chart was rendered and visually inspected.
- The sharing ZIP is checked after extraction, including its per-file hashes.
- All twelve exported six-seed checkpoints preserve their original parameter
  arrays, load with the real feature schema, and pass the evaluation plan/hash
  guards. Export metadata retains the source checkpoint and plan hashes.
- Three-seed aggregation checks complete paired tests and distinguishes the
  predeclared fresh seed-7 8x replay from its historical scores.

The new Docker image has **not** been built or run on a GPU. The original
successful GPU experiment used a VM virtual environment. CPU HTTP tests verify
the harness, not CUDA compatibility, package resolution, model throughput, or
repeatability of the original timings. Run smoke and frozen evaluation on a V100
before labeling a Docker image GPU-validated or sharing it as the team's image.

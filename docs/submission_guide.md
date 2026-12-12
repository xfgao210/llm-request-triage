# Advanced reproduction and recovery

Start with the **[main README](../README.md)** for installation, the CPU smoke
test, offline charts, dashboard launch, the live-demo command and basic troubleshooting.
This guide adds experiment-specific prerequisites and recovery details without
duplicating the basic setup.

## Reproduce an experiment versus regenerate a chart

The README's saved-result command validates committed evidence and redraws charts.
It does not train policies, replay requests or establish new performance results.
The compact [simulator package](../results/presentation-simulator/README.md) records
source/checkpoint hashes, intervals and limitations; the
[real-backend kit](../repro/real-backend-seed7/README.md) has separate portable plans.

Exact historical simulator replay needs the original source-run bundle: prepared
data, matching manifest, selected checkpoint and training record. The compact
package alone does not reconstruct private run paths. Do not edit hashes or
checkpoint metadata to bypass provenance guards. A new preparation/training run
is a new experiment, not guaranteed byte-identical historical weights or timing.

For the final real-backend report select `--six-seeds`. Historical default seed-7
and three-seed snapshots remain available for audit and must not be substituted
for final study scores. Mean P95 latency is not pooled P95, and sample SD across
sequential seed evaluations is not a confidence interval.

## Run new training or scheduling experiments

- [Team pipeline](run_pipeline.md): download/verify pinned BurstGPT 1 data, then
  use `configs/pipeline_smoke.json` for two training episodes and validation before
  attempting the full three-seed workflow.
- [Data access](../data/README.md): licensing, preprocessing, the separate BurstGPT 3
  CSV and checksum requirements. Raw data is deliberately excluded from Git.
- [BurstGPT 3 training notebook](../notebooks/colab_burstgpt3_experiments.ipynb):
  fresh training/validation and explicit test ranges.
- [Switching notebook](../notebooks/colab_burstgpt3_proxy_switching.ipynb): report-only
  mode needs completed run artifacts; scheduling replay needs the complete source
  training/data bundle. Inspect preflight and use a new run name after settings change.
- [Continuous notebook](../notebooks/colab_burstgpt3_continuous_first_test.ipynb):
  reporting boundaries never reset or drain the queue. Long replay can be slow and
  memory-heavy; run a bounded continuous pilot first, not random request thinning.
- [Real-backend kit](../repro/real-backend-seed7/README.md): frozen final checkpoints,
  model/plan checks and GPU reproduction prerequisites. The Docker recipe is not
  GPU-validated; successful historical experiments used VM environments.

Never tune against test outcomes to force a win. Inspected test windows remain
exploratory. The six-seed study, short live demo and simulator experiments use
different protocols and must retain their respective measurement definitions.

## Live backend and protected remote access

The [live-demo guide](../dashboard/LIVE_DEMO.md) documents the actual GPU/model
setup, remote browser controls and rehearsal measurements. The controller does
not download a model or provision a host. The historical V100/vLLM configuration
and RTX 5070/PyTorch adapter have different timing/streaming behavior.

For the short demo, the 20-second excerpt retains every arrival in that interval.
It neither thins requests nor forces a mode change. Staying in one mode is a valid
policy result. For full evaluation, use the original workload rather than treating
the short demo as a held-out benchmark.

The shared runtime is `src/llm_triage/backends/admission.py`; the legacy experiment
module re-exports its public objects. Simulator and real-backend checkpoints have
distinct feature schemas, reward semantics and plan provenance.

[Environment placeholders](../.env.example) are documentation, not auto-loaded
configuration. Export only settings needed for the current process/session.
Remote controls need the exact allowed origin and a freshly generated token of
at least 32 characters. Keys must remain out of Git, URLs and browser storage.
Expose only the protected controller through the documented tunnel, not model
port 8000. Closing the tunnel ends remote access but leaves the model loaded.

Cloud use is optional and billable. Obtain current VM/GPU/disk/network pricing
before launch, set an independent resource cutoff, and verify cleanup separately.
The repo does not promise a universal price or a hard spending cap.

## Experiment recovery

| Symptom | Check / recovery |
| --- | --- |
| Remote HTTP 401/403 | Check the current session key and exact allowed origin. Never paste secrets into URLs or issue logs. |
| Backend errors or cancellation | Inspect `status.json` and logs. Failed/cancelled runs are not scored as completed comparisons. Restart the backend if necessary, then use a fresh run. |
| Checkpoint feature/plan hash mismatch | Use the matching protocol and artifact set. Never replace backend checkpoints with simulator models or edit hashes to bypass guards. |
| Saved evidence hash mismatch | Restore the intended evidence from Git; do not regenerate its manifest to conceal changed values. |
| Old Colab checkout | Restart the kernel after updating code and verify the printed Git revision. Clone the final branch/commit into a fresh runtime if needed. |
| Slow full replay | Use the CPU smoke/offline report first. Full replay can take hours; reporting intervals do not reset state. |
| Reusing changed settings | Use a new result folder/run name. Completed-case caches validate code, data and settings rather than silently mixing runs. |

The demo's Stop action cancels client work only. Stop controller/model-server
processes separately. For a cloud run, independently check the VM, disks,
networking and bucket resources that belong to that run. Preserve checksummed
evidence before deleting results. A stopped VM is not proof of full cleanup.

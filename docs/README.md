# Project guides

- **[Start here: README setup and run instructions](../README.md#setup)** covers installation,
  a no-download smoke test, offline charts, saved playback, live execution and basic troubleshooting.
- [Advanced reproduction and recovery](submission_guide.md) covers experiment-specific
  prerequisites, provenance checks, protected remote access and failed-run recovery.
- [As-built architecture](../TECH_DESIGN.md) documents the separate simulator and real-backend protocols.

## Final results and demonstrations

- [Results notebook](../notebooks/dynamic_switching_results.ipynb): six-seed results, limitations, diagnostics, and reproduction code.
- [Six-seed real-backend report](../results/real-training-six-seeds-20261130/README.md): final full-study comparison.
- [Real-backend training](real_backend_training.md): training and evaluation protocol.
- [Reproduction kit](../repro/real-backend-seed7/README.md): frozen plans, checkpoints, hashes, and commands.
- [Dashboard](../dashboard/README.md): saved-data overview, replay, and decision audit.
- [Live demo](../dashboard/LIVE_DEMO.md): real inference and the short learned-first A/B demonstration.
- [GCP deployment](../deploy/gcp/LIVE_DEMO.md): temporary protected backend setup. A public page alone does not start a GPU.

The full six-seed study and the short demo use different arrival windows. Keep
their results separate. Neither establishes a consistent switching advantage
across workloads.

## Simulation and training workflows

- [Team pipeline](run_pipeline.md) and [simulator](simulator.md).
- [Simulator integration](simulator_integration.md) and [metric definitions](metrics.md).
- [RL environment](rl_environment.md) and [reward design](reward_design.md).
- [Burst switching](burst_switching.md), [policy selector](policy_selector.md), and [pressure selector](pressure_policy_selector.md).
- [Online adaptation](online_adaptation.md) and [baseline capacity sweep](baseline_capacity_sweep.md).
- [Traffic datasets](traffic_dataset_tasks.md), [8x traffic](traffic_8x.md), and [scheduling study](scheduling_study.md).
- [BurstGPT 3 confirmation](burstgpt3_confirmation.md) and [KV-pressure study](kv_pressure_study.md).

## History and maintenance

- [Hengyi's work](hengyi-work.md): links to simulation studies and real-backend work.
- [Initial integration](week1-integration.md) and [initial contribution](week1-hengyi.md).
- [Repository cleanup record](repository_cleanup_plan.md): reviewed branches, backup, completed cleanup, and remaining integration work.

Historical result paths and artifact hashes are intentionally retained. Use the
indexes to navigate them rather than moving files required by reproduction code.

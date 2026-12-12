# Experiment results

## Final real-backend study

- [Six seeds](real-training-six-seeds-20261130/README.md): the final full-study summary for seeds 7, 17, 27, 37, 47, and 57.
- [Switching diagnostics](real-switching-diagnostics-20261202/README.md): queue, DEFER, DROP, and transition analysis.
- [Results notebook](../notebooks/dynamic_switching_results.ipynb): narrative and reproduction code.
- [Reproduction kit](../repro/real-backend-seed7/README.md): frozen plans, selected checkpoints, and verified artifacts.

These real-backend results use synthetic token prompts with recorded token
lengths. Learned switching did not show a stable advantage across all six seeds.

## Live demonstration evidence

`live-demo-seed27-20261207/` contains compact verification summaries:

- `summary.json`: the first two counterbalanced full-trace rehearsal pairs.
- `ab-verification.json`: the automatic FCFS-first full-trace A/B check.
- `quick-ab-verification.json`: the FCFS-first 20-second excerpt check.
- `learned-first-verification.json`: the learned-first 20-second excerpt check.

The short excerpt is an interactive demonstration, not the full benchmark. Its
attainment must not be combined with the full-study averages. Policy order and
window lengths are recorded in each file.

## Historical real-backend evidence

- [Initial backend probe](real-backend-v100-20261125/README.md).
- [Seed 7](real-training-seed7-20261126/README.md).
- [Initial partial training](real-training-20261126-partial/README.md) and [recovery diagnostic](real-training-recovery-diagnostic/README.md).
- [Initial seeds 17/27](real-training-seeds17-27-20261128/README.md) and [their recovery](real-training-seeds17-27-recovery-20261128/README.md).
- [Three-seed summary](real-training-three-seeds-20261128/README.md): an earlier subset, superseded by the six-seed summary for final reporting.
- [Seeds 37/47](real-training-seeds37-47-20261130/README.md) and [seed 57](real-training-seed57-20261130/README.md).

Partial and recovery records explain the experiment history. They are retained
for provenance rather than presented as additional successful evaluations.

## Simulation studies

- **[Presentation simulator evidence](presentation-simulator/README.md)**: native-load,
  24-hour, one-hour switching and longer-replay controls, with checksums and an
  offline chart command. Includes the full five-policy comparison and latency caveats.

- [Scheduling pilots](scheduling-study/README.md).
- [BurstGPT 3 confirmation](burstgpt3-confirmation/README.md).
- [KV-pressure comparison](kv-pressure-study/README.md).
- [8x peak traffic](traffic8x-peak-standard/README.md).
- [Week 1 integration](week1-integrated/REPORT.md) and [KV stress](week1-integrated-kv-stress/REPORT.md).
- [Week 2 training](week2/README.md) and [Week 3 evaluation](week3/README.md).
- Selector artifacts: `policy-selector-v1/` and `policy-selector-pressure/`.

Simulation results and real-inference timings are distinct protocols. Keep the
reported configuration, policy ordering, and measurement definitions with each
result. Verbose local runs remain ignored under `results/runs/`.

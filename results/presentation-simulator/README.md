# Simulator evidence used in the presentation

This is a compact, offline-analysis package for the simulator results. It does
not contain GCP state, raw prompts, the full BurstGPT CSV, per-request/decision
logs, or the original prepared-data bundle. No new experiment ran during export.

## Regenerate charts and tables

From the repository root:

```bash
python -m pip install -e ".[submission]"
python scripts/render_submission_results.py --output results/runs/submission-report
```

The command verifies `artifacts.sha256.json`, outcome counts, timeline totals
and the 15-minute population SD, then writes five charts and `comparison.csv`.
Checked-in `figures/` contains the same plots for immediate reading. A fresh
clone needs neither the original local run folders nor a GPU.

## Included studies and units

| Study | Source interval [start,end) | Arrivals/policy | Arrival multiplier | Queue behavior |
| --- | --- | ---: | ---: | --- |
| Native peak control | [23442330,23443230) | 10,435 | 1 | One 900-second episode |
| One-hour switching | [23249130,23252730) | 13,328 | 8 | Continuous; final drain only |
| First busy 24-hour interval | [21826530,21912930) | 60,274 | 8 | Continuous; final drain only |
| Longer interval, including that prefix | [21826530,22155630) | 152,125 | 8 | Continuous 91h25m; final drain only |

Timestamps are source-relative seconds, not dates. Eight-times arrival speed
compresses source duration by eight while keeping token lengths and the
five-second completion SLO fixed. Reporting bins never reset the queue.

Files include complete five-policy summary tables, the 24-hour 15-minute
timeline/stability data, interval plans, training settings, dataset ranges,
the original 15-feature validation-selected `dqn_seed7.npz`, and provenance.
The native control contains FCFS, length-aware, static SLO-aware, frozen DQN
and adapting DQN; it is not an evaluation of switching policies.

The one-hour package retains **all five** controls, including input-length
admit-only and the original rate-only switch. DQN uses input-length ordering.
The queue guard changes only the return-to-FCFS condition (ratio <=1.2 and all
arrived waiting requests <=8). Eight is a development setting, not an optimum.
No semantic output-length ranker or learned selector is evaluated in this study.

## Findings and qualifications

- Native control: all five policies attain 100% with zero drops.
- One hour: input-length admit-only attains 57.20% with zero drops. Guarded
  switching attains 53.26% with 5.65% drops versus DQN 49.70% / 13.92%.
  This adds 475 on-time requests and avoids 1,102 drops, but P95 TTFT rises
  from 125.86 to 256.70 simulated seconds and first-token coverage changes.
- Twenty-four hours: frozen/adapting DQN attain 51.82% / 52.35%, rejecting
  47.93% / 47.37%. Their bin variability is lower, but rejection is substantial.
- The longer replay does not retain the RL attainment advantage. Do not claim
  that longer horizons inherently favor RL or compare different traffic intervals
  as a controlled horizon-only ablation.

Every attainment/drop fraction uses **all arrivals**. `window_goodput_rps`
counts on-time completions inside the arrival horizon, excluding final-drain
completions. Latency/TTFT percentiles condition on observed outcomes; always
read them with first-token coverage. Fifteen-minute bin SD uses population SD
over bins with >=30 arrivals, not a confidence interval. These single-seed,
reused/inspected test cohorts are exploratory, not a fresh holdout.

Batch=1 timing was measured on RTX 5070/Qwen2.5-0.5B; batch contention is modeled.
Callback CPU cost does not advance simulated time. This is not real-vLLM evidence.
The shared checkpoint has episode progress disabled and uses a training-only
constant output estimate of **51.517886199276816 tokens**. Its reward, hardware,
selected episode (4), source hashes and training limits are in `training_record.json`.
`provenance.json` retains historical code hashes, not a claim that the newly
refactored checkout generated those historical measurements.

## Reproduction boundary and data access

Chart/table reproduction is self-contained. Exact historical scheduling replay
also requires the original prepared trace/manifest and their matching training
record; the original manifest embeds a contributor-specific source path. The
compact package deliberately does not pretend a sanitized derivative has that
original manifest hash. Do not edit checkpoint/provenance guards to bypass it.

For a **new** training/replay experiment, obtain `BurstGPT_3.csv` from the
[BurstGPT project](https://github.com/HPMLL/BurstGPT), verify SHA-256
`2299986a07388aa303ec2c41d1131e756db650a39ed6ef9dfe7cc3d7f9a43b8f`, and follow
[data preparation](../../data/README.md) with the shipped `ranges.json` and
`training_record.json` configuration. The source is about 232 MB. Only token
metadata is used. BurstGPT is CC-BY-4.0; the data recipe retains upstream license
and provenance. New numerical trajectories need not reproduce historical weights.

The maintainer export command is:

```bash
python scripts/export_submission_evidence.py --runs results/runs --output NEW_EVIDENCE_FOLDER
```

That command requires the original completed local run folders, verifies their
recorded artifact hashes, filters the native-load rows, and strips absolute paths
from exported run identities. `source_receipts` records original source hashes
and transformations; `artifacts.sha256.json` covers the derived package inputs.
Generated charts are derivatives outside that input manifest. Preserve this
evidence snapshot rather than overwriting it with a later, differently tuned run.

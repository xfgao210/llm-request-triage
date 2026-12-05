# SLO-aware LLM Request Triage

COMS E6998-007 project. Shared BurstGPT ingestion, scheduling, iteration-level
simulation, and lifecycle-based evaluation.

Start with the [guide index](docs/README.md) or [results index](results/README.md)
to find the final study, reproduction kit, live demo, and historical experiments.

## Real-backend results and reproduction

See the [results notebook](notebooks/dynamic_switching_results.ipynb) for completed
simulation and V100 experiments, queue diagnostics, limitations, and reproduction
code. The [final six-seed report](results/real-training-six-seeds-20261130/README.md)
finds 17.44% mean 8x SLO attainment for learned switching versus 16.00% for FCFS,
with worse mean P95 latency and inconsistent gains. Burst switching averages
6.49%. Dynamic switching has not shown a stable advantage.

The [reproduction kit](repro/real-backend-seed7/README.md) includes saved plans,
selected checkpoints, artifact checksums, and an optional container recipe.
Use `--six-seeds` for the final results; `--complete` retains the historical
three-seed artifacts. Successful cloud runs used a VM environment; the container
image has not been built or GPU-validated.

## Interactive dashboard

Open the [hosted experiment observatory](https://hennyi-yin.github.io/llm-triage-dashboard/)
to explore all six seeds, attainment/latency trade-offs, recorded queue playback,
and switching diagnostics. Playback uses saved evidence and starts no inference jobs.

To run locally, use `node dashboard/server.mjs` and open http://127.0.0.1:4173.
No dependencies or API keys are required. See the [dashboard guide](dashboard/README.md)
for provenance, validation, and deployment details.

## Run

Python 3.11+. Baseline runs use the standard library. Run from the repository root:

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
python scripts/prepare_burstgpt.py
python experiments/run_burstgpt.py
```

Trace preparation downloads the pinned ~51 MB BurstGPT CSV and license, verifies
its SHA256, and creates chronological train/validation/test windows. Use
`--source /path/to/BurstGPT_1.csv` for a verified local copy. Raw/processed traces
and verbose run logs are ignored by Git.

The integrated baseline command runs FCFS, length-aware, and static SLO-aware
policies on the same validation windows through `SimulatorExecutor`, collecting
TTFT, completion SLO attainment, throughput, goodput, drops, and unfinished work.
It uses the RTX 5070/Qwen service profile and simulated paged KV-cache constraints.
Batch contention is an uncalibrated assumption; these are simulation results.

See [integration instructions](docs/week1-integration.md) and the
[retained results](results/week1-integrated/REPORT.md).
An additional [artificial KV stress scenario](results/week1-integrated-kv-stress/REPORT.md)
exercises capacity pressure and preemption on the same validation cohort.

## Run training and evaluation end to end

For BurstGPT 3, use the [Colab training and scenario notebook](notebooks/colab_burstgpt3_experiments.ipynb).
It prepares explicit time ranges, trains and validates DQN, optionally evaluates
frozen test scenarios, and exports charts and a shareable HTML report.
For a separate past-feedback-only experiment, use the
[online adaptation notebook](notebooks/colab_burstgpt3_online_adaptation.ipynb).
It trains clock-disabled models at mixed arrival loads, then compares all three
baselines with frozen/adapting DQN on short paired windows. The default full
comparison selects five disjoint windows per group at 8×; arrival multipliers
and window count remain configurable. It includes workload descriptors,
TTFT/coverage metrics, per-policy caching and a unified report.
Quick mode runs only the unchanged 8× peak condition with all five policies
and one seed; full mode enables the entire configured comparison.
Quick mode does not thin requests or shorten windows. Shorter, undertrained
smoke-test training is a separate explicit option.
The stability workflow adds consistent elapsed-time bootstrapping, a conservative
online-update budget, and reward/action/Q-value diagnostics. These are development
ablation controls, not a demonstrated policy improvement; changing discount
semantics requires fresh training. Reward weights and the default traffic stay fixed.
Only the CSV is required; no prior
results ZIP is needed. See the [protocol](docs/online_adaptation.md).
Both notebooks offer `DEVICE="auto"` (CUDA minibatch learning when available,
CPU fallback), or explicit `cpu`/`cuda`. Simulation remains CPU-based; GPU mode
is optional and may not be faster for this small network.

For evaluation without retraining, use the
[continuous replay notebook](notebooks/colab_burstgpt3_continuous_first_test.ipynb)
with a completed source run and its prepared data/checkpoint. It defaults to a
one-hour pilot inside the first test range, retaining every request in that
interval. Queues never reset at reporting boundaries; 5/10/15-minute source-time
reports can be regenerated without replaying. Full-range mode is explicit and
can be very slow and memory-heavy. The preflight confirmation defaults off.

For an integrated ordering/admission/switching comparison, use the
[input-length proxy switching notebook](notebooks/colab_burstgpt3_proxy_switching.ipynb).
It reuses a completed length-aware, clock-disabled training run and its original
prepared data. Five frozen controls compare FCFS, input-length admit-only,
input-length DQN, the original causal FCFS/DQN burst switch, and the same switch
with a total-waiting-queue recovery guard. Only the guarded policy delays return
to FCFS until the arrival ratio and waiting backlog both recover. Its default
queue limit of 8 requests is a development setting, not a validated optimum.
Use validation before freezing this setting for test. The selected scenario is
one continuous source hour at 8×, `[23249130,23252730)`, extending the earlier
calm/surge interval forward without policy-based selection. All 13,328 requests
are retained, with five-source-minute reporting and no internal queue resets.
There is no retraining or request sampling. A separate option retains the short
five-minute validation check and the earlier 15-minute test windows.
The notebook exports charts, switch traces, an HTML report and a sharing ZIP;
completed cases can be reused without simulation. This uses input-length proxy
ordering, not the semantic OPT ranker or a learned selector. CPU callback cost
is recorded separately and excluded from simulated serving latency. It does
not demonstrate the proposed semantic-ranker pipeline on a real backend.
The focused presentation view shows FCFS, DQN and the queue-guarded hybrid.
`REPORT_ONLY=True` regenerates it from saved results without replay, preserving
the full comparison as backup. To rerun only those three, set
`REPORT_ONLY=False` and use a new run name; `REPLAY_POLICIES` controls which
independent cases run. Omitted controls are not evidence of RL superiority.

Before retraining, use the [baseline capacity notebook](notebooks/colab_burstgpt3_capacity_sweep.ipynb)
to compare FCFS, length-aware, and static SLO-aware on short development windows
at increasing arrival rates. It diagnoses deadline misses and queueing, caches
completed cases, and exports a team report without training or replaying the
held-out test groups. See the [capacity sweep guide](docs/baseline_capacity_sweep.md).

From a checkout with Python 3.11 or 3.12, install the package and run:

```bash
python -m pip install -e ".[dev,rl]"
python -m experiments.run_pipeline
```

The pipeline prepares BurstGPT, trains three DQN seeds, reloads the checkpoints,
and compares them with the rules on validation. See the
[team run guide](docs/run_pipeline.md) for the quick check, custom training
settings, and the KV pressure experiment. The original Week 2 run is recorded
in [its results folder](results/week2/README.md).

## Reproduce the Week 3 holdout

From this checkout with Python 3.12:

```bash
python -m pip install -e ".[rl]" gymnasium==1.4.0 numpy==2.5.4
python -m experiments.reproduce_week3
```

The second command prepares BurstGPT, rebuilds the three validation-selected
checkpoints, checks their hashes, and runs the paired test comparison. See
[the Week 3 results](results/week3/README.md) for the replay settings and output files.

## Components

- [Hengyi's experiments and review order](docs/hengyi-work.md).

- [Small learned FCFS / DQN selector](docs/policy_selector.md): offline
  same-state rollouts, a shallow decision tree, and paired validation against
  fixed policies and burst-based switching.
- [KV-pressure selector comparison](docs/pressure_policy_selector.md): the
  existing 4,096-token scenario and standard-cache control, with common
  length ordering and the original causal 5% drop allowance.
- [Full peak-heavy window at native 1x / 8x traffic](docs/traffic_8x.md):
  all 10,435 requests, frozen policies and explicit multiplier semantics.

- [Burst-aware FCFS / frozen-DQN switching](docs/burst_switching.md): causal
  arrival-rate detection, hysteresis, per-episode switch traces, and paired
  validation against fixed policies. Development thresholds require validation.

- [Workload pipeline and original Week 1 handoff](docs/week1-hengyi.md).
- [Simulator architecture](docs/simulator.md): continuous batching, paged
  KV-cache allocation, recompute preemption, and a steppable kernel.
- [RL environment wrapper](docs/rl_environment.md): Gymnasium-compatible
  `TriageEnv` around `TriageKernel`, normalized observation builder with strict
  output-length masking, action feasibility masking (`ADMIT`, `DEFER`, `DROP`),
  configurable invalid-action handling, and `RLPolicyCallback` evaluation adapter.
- [Metrics](docs/metrics.md) and [simulator integration contract](docs/simulator_integration.md).
- [Technical design](TECH_DESIGN.md).

The original assumed-rate CPU results remain archived in `results/week1/`, but
the temporary reference runner has been retired. Both BurstGPT and synthetic
smoke workloads now run through the shared simulator. Use
`python experiments/run_baselines.py` or the
[Colab notebook](notebooks/colab_baselines.ipynb) for a small local example.

## Reward shaping

The shared asymmetric reward model under `src/llm_triage/rl/` rewards on-time
completion, penalizes late computation and proactive drops at different
magnitudes, charges for deferral, and includes terminal completion and
drop-all guardrails. RL environments consume the stable `RewardModel`
interface, whose canonical implementation is `AsymmetricRewardModel`; reward
weights and formulas remain outside the environment. The formula, initial
untuned weights, and information boundary are documented in
[`docs/reward_design.md`](docs/reward_design.md).

## Contributions

- Vikas Chelur: core simulator architecture, resource management, and Week 2 RL environment wrapper.
- Xiaofei Gao: evaluation engine, advanced baseline schedulers, and visualization workflow.
- Hengyi Yin: BurstGPT pipeline, FCFS, GPU calibration, and integration/reproduction.
  See the [experiment overview](docs/hengyi-work.md).

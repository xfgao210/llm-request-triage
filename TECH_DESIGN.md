# Technical Design: SLO-Aware LLM Request Triage

**Status:** As-built submission architecture

**Last updated:** 2026-12-12

**Owners:** Hengyi Yin, Xiaofei Gao, Vikas Chelur

## 1. Scope and findings

The project studies request admission under bursty LLM workloads. Policies choose
ADMIT, DEFER or DROP and are compared on identical arrival/token workloads.
The implementation has two distinct execution paths: an iteration-level simulator
and real wall-clock admission in front of an LLM server. They share the DQN
implementation, but **not** observation schemas, rewards or timing semantics.
Simulator checkpoints cannot be substituted for real-backend checkpoints.

Double-DQN is the implemented learner; PPO was an early option and was not
implemented. Replay buffers reuse interactions, validation selects checkpoints,
and final evaluation freezes weights unless explicitly testing online adaptation.
The six-seed real-backend study does not establish a consistent switching advantage.
The semantic output-length ranker is implemented separately; its full integration
with real-backend switching has not been evaluated.

See the [README](README.md#setup) for setup/run commands and
[advanced reproduction](docs/submission_guide.md) for recovery and provenance details,
[results index](results/README.md) for evidence, and
[simulator presentation package](results/presentation-simulator/README.md) for
the native, 24-hour and switching results.

## 2. Implemented architecture

```mermaid
flowchart TB
  B[BurstGPT arrival and token metadata] --> W[Shared workload preparation]
  W --> K[Simulator: TriageKernel]
  K --> O[Sanitized simulator observations and action masks]
  O --> S[Baseline, DQN or burst-switch scheduler]
  S --> K
  K --> M[Lifecycle metrics and simulator reports]
  W --> P[Portable real-backend plan]
  P --> A[RealAdmission: client-side waiting and HTTP in-flight state]
  A --> R[Actor: FCFS, DQN, burst or learned selector]
  R --> A
  A --> V[Real vLLM or demo model server]
  V --> A
  A --> L[Real request outcomes and progress telemetry]
  D[Browser live-demo controls] --> A
  L --> D
  E[Saved six-seed evidence] --> H[Read-only dashboard playback]
```

The diagram shows separate protocols, not one interchangeable event interface.
The simulator controls batching, paged KV allocation and preemption. RealAdmission
controls requests **before** submission to the backend and does not preempt,
cancel or reorder requests already inside vLLM. HTTP in-flight counts are not GPU
batch occupancy. Stopping the demo cancels client tasks, not the model server.

## 3. Code ownership and boundaries

| Responsibility | Authoritative implementation | Consumers |
| --- | --- | --- |
| Requests, iteration timing, KV/resource state | `src/llm_triage/simulation/` | Baselines and Gymnasium environment |
| Baselines, candidate ordering and switching | `src/llm_triage/scheduling/` | Simulator evaluation and training |
| Gymnasium, observations, masks, DQN, rewards, ranker | `src/llm_triage/rl/` | Trainers, evaluation, real-backend actors |
| Workload transforms and chronological windows | `src/llm_triage/workload/` | Scripts, notebooks, experiment runners |
| Simulator lifecycle accounting | `src/llm_triage/metrics/`, `evaluation/` | Baseline and RL reports |
| Real client admission loop and actors | `src/llm_triage/backends/admission.py` | Live demo, backend training/evaluation |
| CLI orchestration, HTTP demo controls, reports | `experiments/`, `scripts/` | Reviewers and notebooks |
| Browser UI and local asset server | `dashboard/` | Saved playback and protected live controls |
| Notebook orchestration | `notebooks/` | Local Jupyter and Colab |
| Portable artifacts | `repro/`, compact `results/` folders | Offline analysis and GPU reproduction |

`experiments/real_admission.py` is a compatibility import shim, not a duplicate
implementation. The live controller and current backend experiment runners import
the shared runtime directly. Existing historical commands still work.

## 4. Simulator contracts

- `Request` holds environment truth, including output length and lifecycle state.
- `RequestView` / `CandidateView` expose arrived, policy-visible attributes and
  estimates. Hidden output length and future arrivals are excluded.
- `SimState` is a sanitized resource/queue snapshot. `total_waiting_count` counts
  all arrived waiting work, including deferred/preempted work, while eligible
  candidates are a separate subset.
- `SchedulerCallback.decide(state)` returns an action or a request-specific
  `Decision`. Optional priority functions control candidate ordering.
- `TriageKernel` owns state transitions. `TriageEnv.reset/step` wraps that kernel
  and does not maintain a separate simulator.
- `RewardModel.reward(Transition)` is implemented by `AsymmetricRewardModel`;
  the environment does not embed reward formulas.

Simulator rewards include on-time success, late completion, proactive rejection,
bounded deferral, wasted service and terminal guardrails. Weights are experiment
configuration, not demonstrated optimal values. See [reward design](docs/reward_design.md).

The simulator uses measured RTX 5070/Qwen batch=1 timing with modeled, unvalidated
batch contention. Callback CPU overhead is diagnostic and does not advance the
simulated serving clock. These measurements do not establish real-GPU throughput.

## 5. Real-backend contracts

`RealAdmission(session, base_url, model, ...).run(workload, actor, ...)` accepts
chronological request dictionaries and returns one outcome per arrival, decision
logs and aggregate measurements. Optional progress callbacks feed live telemetry.
`Actor(state, mask, now)` returns the admission action and learning action
(admission action for fixed DQN, selected mode for hybrid policies).

The historical backend protocol uses:

- Fifteen numerical features describing request wait/slack, local waiting queue,
  HTTP requests in flight, past traffic/outcomes, defers and drop allowance.
- A 32-request client limit, five-second completion SLO, 0.25-second retry,
  at most 20 policy deferrals and a causal 5% drop allowance.
- Rewards of +1 for on-time completion, -1 for late completion/error, -0.2 for
  rejection and -0.02 per second of policy defer. These differ from simulator rewards.
- Frozen Qwen2.5-0.5B weights. Training updates the admission DQN and, separately,
  a two-action Double-DQN selector choosing FCFS or frozen DQN.
- Repeated valid input-token IDs and forced output lengths matching the trace,
  with EOS ignored. This measures scheduling/timing, not answer quality.
- Pinned V100/vLLM configuration and checkpoint/plan/feature-schema guards.

Full settings, model revision and failure handling are in
[real-backend training](docs/real_backend_training.md). New text prompts and
semantic ranking would constitute a separate experiment, not the historical study.

## 6. Ordering and switching

Simulator candidate selection and admission are composable. Length-aware
ordering uses policy-visible estimates, not realized output truth. The ranker
provides ordinal output-length ranks with explicit feature-schema compatibility.

The simulator burst switch compares recent versus reference arrival rates and
uses hysteresis and a minimum dwell. The optional queue-recovery guard changes
only the return-to-FCFS condition: the arrival ratio and total waiting backlog
must both recover. A threshold of 8 is a development candidate, not a universal
optimum. This guard is **not** integrated into the real-backend Actor.

Real-backend burst switching and the learned selector are separate implementations
with their own historical thresholds and dwell rules. Do not equate their results
with the simulator queue-guard experiment.

## 7. Configuration, data and artifacts

Configuration-driven experiment runners use **JSON**, Python dataclasses and CLI
arguments, not a central YAML loader. Live-controller secrets/settings use
explicit environment variables; `.env.example` documents them but is not auto-loaded.

BurstGPT 1 has a pinned download/preparation recipe. BurstGPT 3 uses explicit source
timestamps and a verified source CSV. Source timestamps are relative seconds, not
calendar timestamps. Range selection, split gaps, filtering and hashes live in
the prepared manifest. See [data access](data/README.md).

Training windows, validation selection and test windows are chronological.
Some reported test windows were inspected repeatedly during development; results
are exploratory and are not represented as untouched holdout estimates.
Continuous reporting bins do not reset the queue. Only the final interval end drains.

Raw traces, large logs, private cloud state, credentials and generated run folders
remain ignored. Compact summaries, configurations, provenance, figures and selected
portable checkpoints are retained. The simulator evidence package supports offline
chart regeneration. Exact historical simulator replay additionally requires the
original prepared-data bundle/provenance; fresh training is a new experiment.

## 8. Metrics

For all arrivals N in the selected cohort:

```text
SLO attainment = on-time completions / N
drop rate = explicit drops / N
TTFT = first-token timestamp - arrival timestamp
completion latency = completion timestamp - arrival timestamp
```

Drops and unfinished requests count as SLO misses. Latency percentiles condition
on observed outcomes and must be read alongside coverage and rejection.

Simulator in-window goodput counts on-time completions within the arrival horizon.
Historical real-backend goodput divides all cohort on-time completions, including
drain completions, by the arrival horizon. They are different definitions and must
not be pooled. Queue reporting concerns simulator/client queues, not undocumented
real GPU internals. Fifteen-minute stability SD is descriptive population SD across
eligible bins, not a confidence interval or guarantee of per-request fairness.

## 9. Demo and safety

The saved dashboard is a read-only view of committed evidence and starts no inference.
The live controller runs bounded real requests using saved checkpoints. The browser
selects a workload and policy and displays actual telemetry; no switches are forced.

Backend/model loading is a separate prerequisite. Local services bind to loopback.
Remote browser controls require a strong session token and exact allowed origin.
Tokens stay out of URLs, source files and browser storage. Cloud provisioning and
billing controls are separate from starting/stopping the demo.

The local PyTorch demo adapter uses fixed batches and sends text after batch
completion. Its timing/TTFT is not interchangeable with historical vLLM streaming.
See [live tutorial](dashboard/LIVE_DEMO.md) for backend identity, limits and failure recovery.

## 10. Validation and limitations

Unit/integration tests cover leakage, transitions, metrics, rewards, schema
compatibility, frozen checkpoint reuse, HTTP failure accounting and demo controls.
Demo tests include mock-backend end-to-end requests, invalid input, unavailable
backend, cancellation, overlapping-run rejection and authentication/origin checks.
CI also runs a real synthetic simulator workload and verifies evidence/dashboard assets.
Mock-server checks validate integration, not GPU performance.

No training, inference, paid cloud resource or model download is required to run
the submission test suite and saved-results chart commands. Actual model serving
requires a compatible GPU environment documented separately. The container recipe
is not GPU-validated. The selected cohorts, one small model, hardware assumptions,
rejection/latency tradeoffs and negative results bound the conclusions.

## 11. Contributions

- Vikas Chelur: core simulator/resource management, RL environment and ranker.
- Xiaofei Gao: evaluation, advanced baselines, reward shaping, simulator reporting
  and queue-recovery switching comparison.
- Hengyi Yin: workload pipeline, GPU calibration, DQN/backend studies and live dashboard.

The team owns integration and submission reproducibility together. Historical
experiment records retain their original hashes and protocols after source relocation.

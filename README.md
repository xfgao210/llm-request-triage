# SLO-aware LLM Request Triage

COMS E6998-007 project investigating whether ADMIT, DEFER and DROP decisions,
combined with policy switching, improve LLM serving under bursty traffic.
The repository includes a shared simulator, Double-DQN policies, real-backend
experiments, a browser demo, and retained evaluation evidence.

## Main findings and scope

- At native load, all five policies in the simulator peak control attain 100%.
- In the one-hour 8x simulator replay, queue-guarded switching improves attainment
  and dropping versus fixed DQN, but input-length ordering still leads attainment.
- RL's 24-hour stability benefit costs substantial rejection; its attainment
  advantage does not persist in the longer replay.
- The [six-seed real-backend study](results/real-training-six-seeds-20261130/README.md)
  finds 17.44% mean 8x attainment for learned switching versus 16.00% for FCFS,
  with worse mean P95 latency and inconsistent gains. No stable advantage is established.

Simulation, saved playback and live inference are separate execution paths.
The real-backend study uses synthetic tokens preserving trace lengths, not natural
prompt answers. The semantic ranker and simulator queue guard are not an evaluated,
combined real-backend pipeline. See the [as-built design](TECH_DESIGN.md).

## Setup

Run from the repository root. Use **Python 3.11 or 3.12** for the CPU workflow,
tests and charts. **Node.js 18+** is needed for the dashboard and its asset checks.
The following CPU commands need no GPU, API key, private archive, raw dataset or
model download. Installation needs internet access.

```bash
git clone https://github.com/xfgao210/llm-request-triage.git
cd llm-request-triage
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[submission]"
```

On Windows, use `python -m venv .venv`, then
`.\.venv\Scripts\Activate.ps1` instead of `source`. If activation is restricted,
run `.\.venv\Scripts\python.exe` directly.

Before the submission PR merges, check out its reviewed branch/commit instead
of an older main. Record `git rev-parse HEAD` with a reproduction. Notebook clone
cells default to `main` for the submitted tree; choose the PR branch during review.

The `submission` extra matches CI dependencies. It excludes PyTorch, CUDA,
language models and Jupyter. For notebooks, additionally install
`python -m pip install -e ".[notebooks]"`, then run `python -m jupyterlab`.
Optional `gpu` and `ranker` dependencies are separate from the basic workflow.

## Quick CPU smoke test

```bash
python experiments/run_baselines.py --duration 5 --requests 10 --output-dir results/runs/submission-smoke
```

This runs **actual shared simulation**, not saved results. The representative
input is seed 42, ten arrivals over five simulated seconds, a three-second
completion SLO and a synthetic burst multiplier of three.

Expected output:

| Policy | SLO attainment | Drop rate | Throughput / goodput |
| --- | ---: | ---: | ---: |
| FCFS | 1.000 | 0.000 | 2.000 requests/s |
| Length-aware | 1.000 | 0.000 | 2.000 requests/s |
| Static SLO-aware | 1.000 | 0.000 | 2.000 requests/s |

The output directory contains `baseline_requests.csv`, `baseline_summary.csv`
and `baseline_config.json`. Request records include arrival, first-token and
completion outcomes. These synthetic numbers check integration, not final policy
performance. New experiments should use a new output directory.

## Regenerate results without training

```bash
python scripts/render_submission_results.py --output results/runs/submission-report
python repro/real-backend-seed7/verify.py
python repro/real-backend-seed7/report.py --six-seeds
python dashboard/check_data.py
node dashboard/validate.mjs
```

Expected outputs and checks:

- The chart command writes five PNGs and `comparison.csv`, validating source
  checksums, outcome counts, 24-hour timeline totals and stability SD.
- The backend verifier validates **40 artifacts**. The report explicitly prints
  the final six-seed aggregates; without `--six-seeds` it shows superseded seed 7.
- Dashboard checks validate **48 records, 24 recorded traces and 164 transitions**.

The [simulator evidence package](results/presentation-simulator/README.md) contains
all five controls, a frozen checkpoint, settings, provenance and ready-made charts.
The [backend reproduction kit](repro/real-backend-seed7/README.md) includes final
plans/checkpoints and historical sets. Chart regeneration does not replay requests
or train a model. Exact historical simulator replay requires additional original
prepared data; see [advanced reproduction](docs/submission_guide.md).

## Launch the dashboard

For saved-result playback, only Node.js is required:

```bash
node dashboard/server.mjs
```

Open **http://127.0.0.1:4173**. Explore Overview, select a seed/policy in Replay Lab,
and inspect Decision Audit. The dashboard loads bundled evidence without API keys,
npm installation or inference jobs. Ctrl+C stops the local server.

The [hosted dashboard](https://hennyi-yin.github.io/llm-triage-dashboard/) provides
the same saved-evidence view. Playback is **not live inference**.
See [dashboard documentation](dashboard/README.md) for provenance and limitations.

## Run the live inference demo

This path needs an **already-running compatible GPU/model backend**. Model setup,
loading and any cloud costs are separate from the CPU quickstart. Follow the
[backend prerequisites](dashboard/LIVE_DEMO.md#start-locally): the pinned V100/vLLM
configuration and the RTX 5070/PyTorch demo adapter have different timing semantics.
The container recipe is not GPU-validated. A Mac CPU is not a supported substitute
for reproducing the GPU measurements.

With the model server available on localhost:8000 and the Python environment active:

```bash
python -m experiments.live_learned_demo --base-url http://127.0.0.1:8000 --port 4174
```

Open **http://127.0.0.1:4174**, verify the ready/model indicator, select seed 27 and
the 20-second original-trace excerpt, then run the A/B comparison. This sends real
requests and displays actual queue/outcome counters and selected modes. Switches
and a policy win are not guaranteed. The full 8x trace has 10,435 arrivals over
112.5 seconds plus drain. Completed runs save configuration, status, telemetry and
outcomes under ignored `results/runs/live-learned-demo/<run-id>/`.

The client uses synthetic token IDs matching trace input/output lengths.
Vikas's meaningful text prompts and semantic ranker are separate components, not
the input used in the six-seed study. The shared admission implementation is
`src/llm_triage/backends/admission.py`; historical experiment imports remain compatible.

The optional settings are documented in [`.env.example`](.env.example). It is
**not automatically loaded**. An existing model API may need `TRIAGE_API_KEY`.
Remote browser controls require an exact allowed origin and a fresh strong session
token; use the [protected-access instructions](dashboard/LIVE_DEMO.md), never expose
model port 8000 or put secrets in URLs or Git.

The Stop button cancels client work only. Stop the controller and model server
separately. For cloud hosts, obtain a current price estimate, enforce an independent
resource deadline, and verify cleanup. Closing a tab does not delete a VM or cap
spending. CPU simulation, chart rendering and saved playback need no paid API.

## Tests and troubleshooting

```bash
python -m pytest -q
```

The suite includes unit/integration tests, mock-backend demo smoke tests, invalid
input and service-error handling, leakage checks, frozen checkpoints and evidence
validation. Optional dependency tests may skip. Mock-server tests verify wiring,
not real GPU performance. CI uses the same `submission` dependency group.

| Symptom | Recovery |
| --- | --- |
| `No module named llm_triage` or missing test dependencies | Activate the intended environment, install `.[submission]` from the repo root, and check `python -m pip --version`. A plain `.[dev]` install is insufficient for the full suite. |
| Port 4173/4174 already occupied | Stop only your existing server, or change `PORT` for playback / `--port` for the live controller and update the browser URL. |
| Live backend unavailable / HTTP 503 | Start/check the model server and its `/v1/models` endpoint. Saved playback does not demonstrate GPU connectivity. |
| Invalid input / HTTP 400, or run active / HTTP 409 | Use a supported workload/checkpoint, then wait for completion or press Stop before starting another run. |
| Missing Jupyter | Install `.[notebooks]` in the intended environment, then run `python -m jupyterlab`. |

For checkpoint mismatch, failed runs, remote authentication and slow full replays,
see [advanced reproduction and recovery](docs/submission_guide.md).

## Experiment and architecture guides

| Task | Guide |
| --- | --- |
| New trace-based baseline runs and short/full DQN training | [Team pipeline](docs/run_pipeline.md) |
| Data sources, licensing and preprocessing | [Data access](data/README.md) |
| Fresh BurstGPT 3 training/scenario evaluation | [Training notebook](notebooks/colab_burstgpt3_experiments.ipynb) |
| Frozen versus adapting policies | [Adaptation notebook](notebooks/colab_burstgpt3_online_adaptation.ipynb), [protocol](docs/online_adaptation.md) |
| Continuous replay without queue resets | [Continuous notebook](notebooks/colab_burstgpt3_continuous_first_test.ipynb) |
| Input-length ordering and queue-guarded switching | [Switching notebook](notebooks/colab_burstgpt3_proxy_switching.ipynb), [switch design](docs/burst_switching.md) |
| Capacity diagnosis before training | [Capacity notebook](notebooks/colab_burstgpt3_capacity_sweep.ipynb) |
| Original Week 3 holdout and its pinned environment | [Week 3 reproduction](results/week3/README.md) |
| Simulator, metrics, rewards and interfaces | [Technical design](TECH_DESIGN.md), [guide index](docs/README.md) |
| Final six-seed study, failure diagnostics and historical results | [Results index](results/README.md), [results notebook](notebooks/dynamic_switching_results.ipynb) |

Full replay/training can take hours. Use validation for settings selection, report
reused/inspected test windows as exploratory, and keep simulator and real-backend
measurements separate. The detailed experiment guides retain historical protocols.

## Contributions

- Vikas Chelur: core simulator/resource management, RL environment and ranker.
- Xiaofei Gao: evaluation, advanced baselines, reward shaping, simulator reporting
  and queue-recovery switching comparison.
- Hengyi Yin: workload pipeline, GPU calibration, DQN/backend studies and live dashboard.

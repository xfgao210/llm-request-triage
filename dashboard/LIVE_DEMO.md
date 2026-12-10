# Live learned-switch demo

The hosted interface is **https://hennyi-yin.github.io/llm-triage-dashboard/live.html**.
The link opens the dashboard's **Live learned switch** tab. Navigating between
dashboard tabs preserves the live controller connection and workload settings.
Reloading or closing the browser tab clears the access key; enter it again to reconnect.
It connects to a running GPU controller; GitHub Pages itself does not execute
Python or inference. Open **Connect a GPU backend**, enter its HTTPS origin and
presenter access key, and connect. Keys are kept only in tab memory and sent
as Authorization headers, never in URLs, repository files, or browser storage.

For a controller accessed through an HTTPS tunnel, set these environment
variables before starting it (PowerShell example):

```powershell
$env:TRIAGE_DEMO_ORIGIN = 'https://hennyi-yin.github.io'
$env:TRIAGE_DEMO_TOKEN = python -c "import secrets; print(secrets.token_urlsafe(32))"
python -m experiments.live_learned_demo --port 4174
```

Use a fresh random key each session and provide it only to the presenter. Expose
only controller port 4174 through the tunnel, never the model port 8000. The
controller requires the key for health, telemetry, start, and stop, and accepts
cross-origin browser calls only from the configured Pages origin. The run limit,
2,000-request cap, and single-run lock still apply. Closing the tunnel ends remote
access. The computer and model server must stay on during the presentation.

On Windows PowerShell 7, `Start-LiveDemo.ps1` starts a separate protected controller
on port 4175 and a temporary tunnel, then prints the URL and access key. It needs
an already-running local model server and the official `cloudflared` executable:

```powershell
./dashboard/Start-LiveDemo.ps1 -PythonExe ../tmp/review-env/Scripts/python.exe -CloudflaredExe ./tmp/cloudflared.exe
```

Keep that terminal open. Press Enter there to close the tunnel and its controller;
the model server stays loaded. The key is not written to the script or logs.

Open **http://127.0.0.1:4174** after starting the two processes below.
Select a saved checkpoint, choose 300, 1,000, or 2,000 requests, and click
**Launch requests**. Only the learned policy runs. The page shows actual
FCFS/DQN choices, the admission queue, in-flight requests, and DEFER/DROP counts.

## Start locally

From the repository root, install the controller dependencies into a Python
environment:

```bash
python -m pip install -e ".[rl,backend]"
python -m experiments.live_learned_demo --base-url http://127.0.0.1:8000
```

Keep this terminal open. In another terminal, start a model server. The local
CUDA adapter requires a CUDA-compatible PyTorch installation, Transformers, and
the previously downloaded Qwen2.5-0.5B-Instruct directory containing `source.json`.
It verifies the recorded checksums and never downloads model code or weights.
The verified presentation environment uses PyTorch 2.9.0+cu130 and Transformers
4.57.1 on an RTX 5070:

```bash
python -m experiments.serve_torch_demo --model-dir ../models/Qwen2.5-0.5B-Instruct --max-batch-size 4
```

Use the GPU Python environment for that command. On the current presentation
computer, the two interpreters are `../tmp/review-env/Scripts/python.exe` for the
controller and `../.venv-gpu/Scripts/python.exe` for the model server.

An existing vLLM server serving `Qwen/Qwen2.5-0.5B-Instruct` can be used instead.
For a remote backend, tunnel its port to localhost and use `--base-url`; set
`TRIAGE_API_KEY` in the controller environment if required. Both local servers
bind to loopback. The GitHub Pages dashboard contains saved study results and
cannot run this local API.

## Present it

1. Check that the green connection bar names the actual model and backend.
2. Start with seed 27 and 1,000 requests using **Calm → burst → recovery**.
3. Point to the current mode and queue. The burst starts at 10 seconds and ends
   at 20 seconds; the admission queue can continue draining afterward.
4. Read the actual transitions. Staying in one mode is a valid selector output.
5. Wait for **COMPLETE**, or click **Stop** to cancel outstanding client requests.

Suggested narration: “I'm sending a burst of real requests. This card shows
which policy our trained selector is using. The queue and defer counts update
as traffic changes. Any switch here is produced by the saved model.”

## What the measurements mean

- This is a new 30-second presentation workload: 10% of arrivals in the first
  10 seconds, 80% in the next 10, and 10% in the final 10. Steady mode distributes
  arrivals evenly. It is not the original 8x evaluation.
- Token lengths come from the saved test trace; prompt content is synthetic.
  The GPU performs real generation. Selector and admission weights stay frozen.
- The controller uses a 5-second completion SLO, 32 in-flight client requests,
  0.25-second deferral, and the existing 5% causal drop cap. DEFER counts decisions,
  so a request may be deferred more than once.
- The local PyTorch adapter uses fixed batches and sends text after each batch
  finishes. Short requests can incur extra padded generation. Its timings are
  not comparable to historical vLLM results or per-token TTFT.
- Telemetry samples the client admission loop at about 4 Hz; it does not measure
  internal GPU queue occupancy. The live on-time fraction includes pending
  arrivals in its denominator and can change while requests finish.
- The default run limit is 180 seconds. Backend errors stop the run instead of
  reporting them as successful completions. Start rejects overlapping runs.

Each run saves `config.json`, `telemetry.jsonl`, `status.json`, and, on success,
`result.json` under `results/runs/live-learned-demo/<run-id>/`. Configuration
records checkpoint hashes, backend identity, and model revision when available.
Run directories are ignored by Git.

## Verified local smoke run

On December 6, 2026, seed 27 with 1,000 pulse arrivals completed on the local
RTX 5070 / PyTorch backend. The selector changed from FCFS to DQN at 16.389 s
(queue 413) and back to FCFS at 18.473 s (queue 509). The queue peaked at 610;
962 requests completed real generation, 38 were dropped, and there were zero
backend errors. All requests were accounted for after 82.45 s. There were
16,538 DEFER decisions and 170 completions within the five-second SLO.
Checkpoint hashes were unchanged after the run.

The local evidence is in `results/runs/live-learned-demo/20261206T204409Z-5bc2d0/`.
These observations validate the demo wiring, not a policy improvement. Exact
timing and switch points will vary with backend load.

**Stop** cancels client work; it leaves the model server loaded. Close both
server terminals with Ctrl+C when finished. If using a cloud VM, shut down or
delete it separately. This demo does not provision cloud resources.

## Presentation comparison

Select checkpoint **27** and **Original peak-heavy trace · 8×**. Run **FCFS
baseline**, then **Learned switch**. Each run sends the same 10,435 arrival and
token-length pairs over 112.5 seconds to the real backend. Allow extra time for
the queue to drain. The comparison panel retains completed runs for the life of
the controller process and shows all matching runs, including unsuccessful
policy comparisons. Stop cancels a run; cancelled runs are not scored.

The purple mode bands and transition log show actual DQN selections. The main
outcome is the fraction of all arrivals completed within 5 seconds. Drops stay
in that denominator. The trace was previously inspected during the study; this
is an illustrative case, not a new held-out test or a guarantee of improvement.
Synthetic prompt token IDs preserve the recorded input/output lengths.

The rule-based **Dynamic switch** is a separate option from **Learned switch**.
Both retain the same 2-second minimum mode hold and admission limits. The 16×
profile has been removed.

### GCP rehearsal, December 7

Two counterbalanced pairs used FCFS → learned, then learned → FCFS.

| Pair | FCFS on time | Learned on time | Learned switches |
| --- | ---: | ---: | ---: |
| 1 | 12.11% (1,264) | 16.64% (1,736) | 14 |
| 2 | 11.92% (1,244) | 24.70% (2,577) | 20 |

Each episode contained 10,435 arrivals and zero backend errors. Learned dropped
223 and 278 requests; FCFS dropped none. Full runs took about 131–132 seconds.
These are all four rehearsal runs, not a filtered subset. The variation remains
substantial, and this single previously inspected trace does not establish a
general advantage. See `results/live-demo-seed27-20261207/summary.json`.

For a short presentation, review the completed comparisons first, then start a
new learned-switch run and discuss the first 30 seconds while it continues. The
first DQN transition occurred at about 10 seconds in both rehearsals; it is not
forced or guaranteed. Leave the run active to obtain a final score.

### One-click live A/B

Choose **A/B: Learned → FCFS** and click **Start live A/B**. The controller
reserves the GPU experiment for both legs, runs the identical workload under
learned switching, waits 5 seconds after all clients finish, then runs FCFS.
Both legs share an `ab_id`; the comparison panel displays that exact pair.
No inference runs overlap. Each leg retains its own 180-second safety limit.
Stopping or failing either leg prevents the next one from starting.

During the second leg, the dashed purple queue is the first leg's measured learned
queue at the same elapsed time; the solid green line is the new FCFS run.
This overlay compares sequential runs, not simultaneous workloads. It does not
replay inference. Each leg sends fresh HTTP requests to the real model server.
The original trace takes roughly 4.5 minutes for both legs. Completed results
are restored from local status files when the controller restarts.

### Quick presentation preset

**Quick demo · first 20 s of 8× trace** uses the first 2,057 arrivals from the
original 8× workload without changing arrival times or token lengths. Each leg
has a 20-second arrival window, followed by queue drain; the A/B pair targets
roughly one minute in total. All selected requests finish or are accounted for;
there is no forced cancellation at 20 seconds.

The selector's episode-progress feature retains the original 112.5-second
normalization, so shortening the observation window does not rescale its clock.
The excerpt omits later arrivals and is an illustrative demo, not an equivalent
replacement for the full benchmark. Choose the original trace to run all
10,435 requests. Mode switches are still produced by the unchanged checkpoint.

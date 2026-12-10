# LLM Triage — Experiment Observatory

For new GPU requests and live selector telemetry, see [Live learned-switch demo](LIVE_DEMO.md).

A dependency-free dashboard for the completed six-seed real-backend study.
The interface and charts use saved evidence. Playback never calls an inference
endpoint, starts training, or creates cloud resources.

## Public demo

**https://hennyi-yin.github.io/llm-triage-dashboard/**

The [standalone deployment repository](https://github.com/hennyi-yin/llm-triage-dashboard)
hosts the same saved-data dashboard on GitHub Pages. It does not need an inference
server. The original project account has no Pages administration access, so the
public demo is hosted under the contributor account.

`pages.yml` is the standalone repository's deployment workflow template. It checks
the dataset, copies only the seven public assets into the Pages artifact, and
publishes on main pushes. The standalone source manifest records asset hashes.

## Run locally

Node.js 18 or later is sufficient. From the repository root:

```bash
node dashboard/server.mjs
```

Open **http://127.0.0.1:4173**. The server binds only to the local computer and
serves an explicit list of public dashboard assets. No API keys or npm install
are needed. Set `PORT` to use another port.

## Explore

- **Overview:** native/8x traffic, all six seed scores, policy means and sample
  deviations, attainment/latency trade-offs, and an interactive seed matrix.
- **Replay lab:** choose a seed and policy, play/pause/scrub the recorded 8x trace,
  inspect FCFS/DQN mode bands and cumulative outcomes, and export trace CSV.
- **Decision audit:** compare DQN mode time with paired gains, inspect failure
  accounting and pre/post transition windows, and export diagnostic CSV.

The application works offline after local assets load. Outbound GitHub links
open only when selected. Mobile layouts keep wide scientific charts scrollable.
Tooltips support pointer and keyboard focus. Reduced-motion preferences are respected.

## Evidence and limitations

The source is `codex/real-llm-backend` at commit
`71d8676b4713ac243b48233f11497c50afaae598`, captured December 2, 2026.
The newer ranker changes on main are a separate protocol and are not represented
as having been integrated into these historical six-seed experiments.

`data.json` includes the compact six-seed summary, decision diagnostics, 164 switch
windows, and 24 derived replay traces. The traces use one-second samples from
checksummed local request/decision logs. They contain aggregated counters and
no prompt text, credentials, or full per-request records. Existing data is shipped;
the original large archives are not required to run the dashboard.

Waiting requests are reconstructed from offered arrival timestamps minus
admissions/drops at each sample. The admission loop may have observed arrivals
slightly later, so this can differ from decision-event queue peaks. It is not
internal GPU queue occupancy. DEFER includes capacity backoff. Mode-time and
before/after observations do not establish causal switch effects. P95 values
on the overview are means of per-seed P95 values, not pooled percentiles.

The 8x test uses 10,435 arrivals over 112.5 seconds, a five-second completion SLO,
and at most 32 in-flight requests. Qwen weights are frozen; prompts are synthetic
tokens matching trace lengths. The cohort was inspected previously. The 1x/8x
toggle updates overview metrics; replay and transition diagnostics are 8x only.

## Validate or regenerate

```bash
python dashboard/check_data.py
node --check dashboard/app.js
node --check dashboard/server.mjs

# Optional: requires the original extracted local archives referenced by
# results/real-switching-diagnostics-20261202/provenance.json.
python dashboard/generate_data.py
```

The generator verifies every request-log SHA-256 before reducing it. The shipped
dataset checks compare policy summaries and all replay endpoint counters against
the retained study. Server logs and process IDs are local files under ignored `tmp/`.

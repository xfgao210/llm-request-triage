# Training admission policies on the real backend

The [final six-seed report](../results/real-training-six-seeds-20261130/README.md)
supersedes the earlier three-seed conclusion. At 8x, mean attainment is 16.00%
FCFS, 8.11% DQN, 6.49% burst switching, and 17.44% learned switching. Learned
switching has worse mean P95 latency and inconsistent gains. Queue, DEFER and
DROP traces are analyzed in the [diagnostic report](../results/real-switching-diagnostics-20261202/README.md).
Use `--six-seeds` in the reproduction kit for the final checkpoints. Historical
three-seed artifacts remain available with `--complete`.

The real-backend training runs train the scheduling policies against actual vLLM requests.
Qwen weights remain frozen. This is a new experiment; simulator checkpoints are
rejected because the real observation schema differs.

The learner is the existing NumPy Double-DQN, with elapsed-time discounting.
The GPU serves Qwen; the small policy network learns on the VM's CPU. A separate
Double-DQN mode selector learns to choose FCFS or the frozen admission DQN, with
a two-second minimum dwell. The mode selector is distinct from the earlier
counterfactual decision tree. A burst-threshold hybrid is another fixed baseline.

Observations contain only currently arrived requests, local queue slack and
length, outstanding HTTP requests, past arrival rates, observed completion
latency/error history, drop allowance, defer count, and episode progress.
Outstanding HTTP requests are **not** called GPU batch occupancy. Internal KV
state is not estimated from the RTX 5070 simulator. Actual backend metrics are
saved after every episode for inspection, but are not policy inputs in v1.

The adapter admits, defers, or drops requests before submission to vLLM. It does
not reorder, cancel, or preempt requests already inside vLLM. All policies share
the same 32-request client limit, five-second completion SLO, and causal drop
cap: drops may never exceed `floor(arrivals_seen / 20)`. DEFER retries after
0.25 seconds, with at most 20 policy deferrals per request; further capacity
waiting consumes no drop allowance. FCFS never explicitly drops requests.

Rewards between consecutive decisions are +1 per on-time completion, -1 per
late completion/backend error, -0.2 per explicit drop, and -0.02 per second of
policy defer. The final transition includes drain completions. Any backend error
stops the experiment after the episode is saved rather than continuing to train
on an infrastructure failure. These rewards differ from simulator reward shaping.

The plan uses the existing chronological BurstGPT 3 split and checks the prepared
trace hash. Eighteen nonempty training windows and three validation windows are
selected by evenly spaced chronological indices, without looking at outcomes.
Every request in each selected window is retained. Training mixes native 1x,
4x, and 8x arrival timing; SLO and token lengths stay fixed. Validation uses 8x.

Each of seeds 7, 17, and 27 trains admission DQN for 18 episodes, selecting its
checkpoint on validation every six episodes. It then trains the mode selector
for 12 episodes with the admission DQN frozen, validating every four episodes.
Every seed is trained and selected before any test replay is evaluated.
Frozen comparisons include FCFS, DQN, burst switching, and learned switching.
The historical 15-minute peak-heavy cohort `[23442330, 23443230)` contains
10,435 requests; testing uses its complete native 1x and 8x timing. This test
cohort was already inspected in previous work and is not a fresh holdout.

The trace contains no prompt text. The backend receives repeated valid token
IDs with exactly each trace input length, and generates the trace's output
length with EOS ignored. Output truth is available only to the serving harness,
never to the policy observations. This is a token-length/timing replay with
synthetic content, not a recreation of original answers or answer quality.

Serving uses Qwen2.5-0.5B-Instruct at revision
`7ae557604adf67be50417f59c2c2f167def9a775`, V100 FP16, vLLM 0.8.5 V0,
24,576-token context, eager execution, a 24,576-token batch budget,
chunked prefill disabled (unsupported on Volta in vLLM 0.8.5), and at most
32 sequences. These settings differ from the earlier
32-output-token connectivity probe and must not be pooled with its timings.

Run files:

```powershell
python -m experiments.prepare_real_training --processed data/burstgpt3/confirmation-full/processed --output tmp/real-training-plan.json
python -m experiments.train_real_backend --plan tmp/real-training-plan.json --output results/runs/real-training --deadline <absolute-UTC-deadline>
```

`episodes.jsonl` saves summaries; individual JSON files retain all request
outcomes and decisions; `.metrics.txt` files retain backend metrics. Latest
checkpoints are saved atomically after every training episode. Validation best
models use separate paths; a partial run must not be reported as a completed
three-seed comparison.

`goodput_rps` is cohort on-time completions divided by the arrival horizon,
including on-time completions during drain. It is not the simulator's
in-window completion metric. To calculate an in-window rate from the raw rows,
also require `completion_s <= horizon_s`. All SLO attainment denominators include
every arrived request, including drops and errors.

To inspect the active VM through IAP, use the run's recorded VM name and zone:

```sh
gcloud compute ssh VM_NAME --zone=us-central1-a --project=llm-triage-backend --tunnel-through-iap --command='sudo systemctl status triage-training --no-pager; sudo tail -n 10 /opt/triage/training/training.log'
gcloud storage cat gs://RESULT_BUCKET/results/status.json
```

The status file reports the last **completed** episode. The log also shows the
episode currently running. Bucket access is separate from Compute access;
teammates need a bucket role such as Storage Object Viewer to read backups.

The authorized cloud limits are $30 and no more than ten hours. The launcher
reserves $1 for setup/downloads and uses a conservative $3/hour allowance, so
the actual absolute cutoff is 9h40m from launch, with a further ten-minute
training drain/export reserve. This is an estimate-based resource limit, not
a GCP billing-account spending cap. The GPU has no external IP or public API.
CPU preflight prepares all external dependencies and model files. A dedicated
service account has access only to a private result bucket; it has no Compute
permissions or downloaded keys. Once the backend is ready, the temporary NAT
is deleted and Private Google Access handles result backups.

Training runs as `triage-training.service` independently of browser/SSH state.
Results are backed up to the bucket every minute and exported at exit before
shutdown. A Cloud Shell controller verifies the final archive and deletes the
VM/disk and temporary service account, then restores the prior subnet setting.
The cloud GPU termination action is DELETE as a separate deadline guard. The
private bucket is retained for result recovery; do not delete it before saving
the results locally. If the controller disconnects, recover from the bucket and
check cleanup explicitly; do not infer cleanup merely from a stopped process.

## November 26 recovery

The first run stopped in seed 7's ninth training episode after 64 request
timeouts. The eight earlier training episodes and the validation-selected and
latest checkpoints were recovered; the planned three-seed comparison was not
completed. See [the partial run](../results/real-training-20261126-partial/README.md).

Request/access logging was reduced before a bounded replay of the failing
cohort. Both diagnostic replays completed in about one minute without request
errors; this does not establish a policy improvement or fully isolate the
failure cause. See [the diagnostic](../results/real-training-recovery-diagnostic/README.md).

The recovery run starts seed 7 from scratch in `/opt/triage/recovery-seed7`,
using the original training, validation and test windows, episode counts and
arrival multipliers. Its plan contains only seed 7, with seeds 17/27 explicitly
pending. The service is `triage-training-recovery`; backups use the private
bucket prefix `recovery-seed7/`. The original 06:45 New York time cloud cutoff
and $30 run budget remain in force.

Because the Cloud Shell controller disconnected, recovery also uses optional
VM self-deletion after successful final artifact upload. A custom role grants
only `compute.instances.get` and `compute.instances.delete`, with a project IAM
condition matching this one instance's zone/name and expiring at 11:55 UTC.
Compute and storage OAuth scopes are enabled on that VM. This is distinct from
the original launcher's storage-only identity. The private result bucket is
retained; free IAM resources and subnet settings still require final auditing.

The fresh seed-7 recovery subsequently completed at 05:17 New York time, with
18 DQN and 12 selector training episodes, all frozen evaluations, and zero
request errors. See [the completed report](../results/real-training-seed7-20261126/README.md).
All experiment cloud resources were cleaned after the full archive was saved
and checksum-verified locally. Seeds 17/27 remain unrun.

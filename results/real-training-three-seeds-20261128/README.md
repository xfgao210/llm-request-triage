# Three-seed real-backend results

Seeds 7, 17, and 27 have completed policy training and frozen comparisons at
native and 8x arrival timing. The November 28 campaign finished at 08:46 New
York time. Final archives were saved and checksum-verified locally before
temporary cloud resources were cleaned up.

The earlier single-run burst-switching result of 61.18% **did not reproduce**.
The complete comparison does not support a reliable advantage for the burst
rule. Learned switching has the highest mean attainment in the current 8x
comparison, but it loses to FCFS for seed 7 and has substantial variability.

## Primary 8x comparison

Each policy replay contains all 10,435 requests from the same historical
15-minute peak-heavy cohort, compressed into 112.5 seconds. Token lengths and
the five-second completion SLO stay fixed. Attainment includes dropped requests.
All primary 8x evaluations use the same one-second client idle keepalive.

| Policy | Mean attainment | Sample SD | Mean paired gain vs FCFS | Mean of per-seed P95 latencies |
| --- | ---: | ---: | ---: | ---: |
| FCFS | 16.22% | 3.37 pp | 0.00 pp | 15.59 s |
| Admission DQN | 11.67% | 10.30 pp | -4.56 pp | 43.94 s |
| Burst switching | 9.50% | 14.19 pp | -6.72 pp | 16.93 s |
| Learned switching | 22.43% | 10.01 pp | +6.21 pp | 26.26 s |

The latency column averages three P95 values; it is not a pooled P95.
Standard deviations describe three selected-policy evaluations on one cohort,
not confidence intervals or variation across independent traffic datasets.

| Seed | FCFS | Admission DQN | Burst switching | Learned switching |
| --- | ---: | ---: | ---: | ---: |
| 7, fresh 8x replay | 19.96% | 10.97% | 0.93% | 11.74% |
| 17 | 15.29% | 22.30% | 25.88% | 23.98% |
| 27 | 13.42% | 1.72% | 1.70% | 31.59% |

![Per-seed attainment, with means and sample standard deviations](comparison-8x.png)

## Native arrival timing

Mean attainment across the three seeds was 100% for FCFS, 97.11% for admission
DQN, 99.02% for burst switching, and 100% for learned switching. Explicit policy
drops can reduce attainment even when successful completions have low latency.
Seed 7's native replay comes from the original November 26 run; native results
therefore span two client-transport configurations.

## Execution and recovery

The GPU served pinned Qwen2.5-0.5B-Instruct weights on a V100-SXM2-16GB using
vLLM 0.8.5 V0, Torch 2.6.0 / CUDA 12.4, FP16, eager execution, 24,576-token
context/batch limits, 32 client requests and server sequences, and 70% GPU
memory utilization. Qwen weights remained frozen. The admission DQN and a
separate mode selector used NumPy CPU learning, with 18 and 12 episodes per
seed and validation-selected checkpoints.

Seed 7 completed in the original run. Seed 17 completed training and checkpoint
selection in the first November 28 continuation. That continuation stopped
during seed 27's tenth training episode after one HTTP disconnection. Its full
archive and failed request record are retained separately. The incomplete
seed-27 training was discarded, rather than resumed with missing optimizer or
replay state.

The successful continuation reused seed 17's selected weights and all 48 of its
completed training/selection episode records, then retrained seed 27 from
scratch. Restored weights were checked for equality; checkpoint metadata keeps
the parent plan and archive hashes. The successful output has 141 episode
records: 48 restored records and 93 newly executed episodes. Request errors in
these valid records are zero. Both continuation seeds completed 12 frozen
validation replays and eight frozen test replays each.

Client idle keepalive was shortened from 15 to one second to avoid reusing
connections near vLLM's five-second server timeout. No generation retries were
introduced. The formerly failing request subsequently completed in 0.244 s
with correct input/output token counts. This supports the transport diagnosis
but is not a server-side connection trace. Training for seeds 7 and 17 used the
older transport setting; seed 27 used the stabilized setting. Workloads,
features, rewards, learning hyperparameters, and admission/drop limits stayed
fixed.

Before the recovery's test results were observed, the plan specified a fresh
four-policy 8x replay of seed 7 under the stabilized transport. These fresh
scores replace its historical 8x scores in the primary three-seed table,
regardless of whether they improve or worsen performance. The original four
scores remain in `summary.json` under `historical_seed7_8x`.

## Interpretation and limits

- The historical seed-7 burst result fell from 61.18% to 0.93% in the fresh
  replay. FCFS also changed from 28.21% to 19.96%. This is a reproducibility
  concern; the shift cannot be attributed solely to training-seed randomness.
  Transport settings, host scheduling, and wall-clock queue dynamics have not
  been isolated as causes.
- Burst switching beats FCFS only for seed 17 in the primary comparison.
  Learned switching beats FCFS for seeds 17 and 27, with a negative paired
  difference for seed 7. Its higher mean also comes with worse mean P95 latency.
  Neither pattern establishes a stable general advantage with three seeds.
- The cohort was inspected previously. There is one test cohort and one
  primary replay per selected policy/seed, without a fresh holdout or repeated
  evaluation of each fixed checkpoint.
- The backend uses synthetic valid tokens preserving trace lengths, rather
  than original prompt text. These results measure admission/timing behavior,
  not answer quality or production performance for larger models.
- Training transport settings differ across campaigns, and evaluations are
  sequential. The standard deviations include timing variation as well as
  differences between selected policies.

The next investigation should repeat fixed checkpoints and FCFS under controlled
transport and host conditions, then use unseen overloaded training/validation
windows. The current results should not be presented as reproducing the earlier
32.97-percentage-point burst-switching improvement.

## Saved evidence

- `summary.json`: primary per-seed records, means, sample standard deviations,
  paired differences, and the historical seed-7 8x scores.
- `summary.csv`, `per-seed.csv`: compact tables for review.
- `comparison-8x.png` and `.pdf`: the primary three-seed figure.
- `../real-training-seed7-20261126/`: original seed-7 run.
- `../real-training-seeds17-27-20261128/`: aborted continuation, including the
  completed seed-17 training and the failed seed-27 episode.
- `../real-training-seeds17-27-recovery-20261128/`: successful continuation,
  including all detailed request records, decisions, metrics and checkpoints.

The successful continuation archive is saved locally at
`tmp/remaining-seeds/recovery-control-results/final-results.tar.gz`
(42,992,677 bytes), SHA-256:
`fbef9403d7219dcb7be1eeb2169d7339cdd077b5b1bc1446854a60b2d4c7abc0`.

The original $30 additional budget and 09:46 New York time deadline were
retained across retries. The GPU VM, boot disk, temporary router, service
account, and result bucket were cleaned after local recovery; Private Google
Access was restored to its original disabled setting. Actual billed cost has
not been verified.

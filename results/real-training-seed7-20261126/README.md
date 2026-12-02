# Real backend: completed seed-7 run

This is the historical single-run result. The completed three-seed campaign
and fresh seed-7 8x replay did not reproduce its burst-switching improvement.
Use [the complete report](../real-training-three-seeds-20261128/README.md) for
current conclusions; the original records below remain unchanged.

Seed 7 finished on November 26 at 05:17 New York time. The run completed
18 admission-DQN training episodes, 12 selector training episodes, checkpoint
selection, and all frozen evaluations. Across 69 episodes and 105,759 replayed
requests, no backend request errors were recorded. The process exited with 0.
Seeds 17 and 27 were not run.

The backend was Qwen2.5-0.5B-Instruct on a V100 using vLLM. Model weights stayed
fixed; the admission DQN and a separate FCFS/DQN selector were trained. Prompts
were synthetic token sequences preserving trace input/output lengths.

## Peak-heavy replay at 8x

Each policy received the same 10,435 requests from the historical 15-minute
peak-heavy cohort, compressed into a 112.5-second arrival horizon. The completion
SLO remained five seconds. Attainment includes all arrivals, including drops.

| Policy | On time | Attainment | P95 latency | Explicit drops |
| --- | ---: | ---: | ---: | ---: |
| FCFS | 2,944 | 28.21% | 10.45 s | 0 |
| Admission DQN | 3,167 | 30.35% | 10.38 s | 521 |
| Burst-threshold switching | 6,384 | 61.18% | 8.33 s | 388 |
| Learned switching | 3,231 | 30.96% | 13.54 s | 521 |

Burst-threshold switching improved attainment by 32.97 percentage points over
FCFS in this replay. The learned selector did not beat the burst rule and had
higher P95 latency than the other policies. At native 1x timing, FCFS, burst
switching and learned switching achieved 100%; admission DQN dropped one request.

This is one seed and one replay per policy, without confidence intervals. The
peak-heavy cohort had already been inspected in earlier work. Policies ran
sequentially in seeded shuffled order; runtime variation remains a possible
confound. These results do not establish a general or statistically significant
advantage. Frozen validation attainment was identical for all four policies
(1,058/1,061), so those validation windows offered little separation between
policies. Further runs should include more seeds and unseen overloaded cohorts.

The original run failed on timeouts. This separate recovery started from fresh
weights after reducing server logging; its results must not be pooled with the
partial run or the recovery diagnostic.

## Saved evidence

- `summary.csv`: all episode summaries.
- `results/episodes.jsonl`: original summaries, including validation and test.
- `results/*-best.npz`: validation-selected policy checkpoints.
- Individual episode JSON and metrics files: request outcomes and decisions.
- `plan.json`, `config.json`, `hardware.txt`, `packages.txt`, and `training.log`:
  workload, configuration, environment, and execution evidence.

The complete original archive is saved locally at
`tmp/gcp-audit/recovery-seed7-final-20261126.tar.gz` (14,854,245 bytes), verified
against the cloud checksum:
`172d61bd6e47e5935404cdfdc4c83a356c3c3da63e60f2ed896b8da72015b7b9`.

The GPU instance and its boot disk were confirmed absent after completion.
The run retained the original $30 budget and 06:45 cutoff; actual billed cost
has not been verified.

After local checksum verification, the temporary bucket, conditional IAM binding,
custom role, and service account were deleted. Private Google Access was restored
to its original disabled setting; the temporary router was confirmed absent.

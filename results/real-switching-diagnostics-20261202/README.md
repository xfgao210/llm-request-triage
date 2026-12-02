# Queue, defer, and drop diagnostics at 8x

All six seeds (7, 17, 27, 37, 47, 57), all four policies, 24 complete primary replays, and 164 hybrid mode transitions were inspected. Seed 7 uses the fresh transport-confirmation replay. No new inference, training, or cloud resources were started.

## Main findings

- Seed 37 learned switching never enters DQN and drops nothing, yet scores 12.83% versus 19.31% for standalone FCFS. Its loss cannot be attributed to selecting DQN. Selector computation overhead and sequential backend timing are plausible contributors; these logs do not isolate them.
- Seed 47 learned switching spends 69.26% of the admission period in DQN, versus 1.72% for seed 57. Its recorded queue peak is 2,336 versus FCFS's 1,436, and its P95 admission wait is 31.89 s versus 17.19 s. Seed 57 switches back to FCFS at 2.501 s and stays there, giving near-baseline attainment.
- Seed 47 learned switching drops 521 requests, but 427 (81.96%) are already past their five-second deadline. Median time to drop is 27.04 s. These drops are late relative to the SLO and can no longer rescue the dropped requests. They may still save backend work; the records do not quantify that counterfactual.
- Seed 7 learned switching also drops all 521 requests after their deadline. Its P95 admission wait is 47.21 s. Thus, using the full drop allowance does not by itself control queue age.
- A favorable example is seed 17 burst switching at 37.376 s: the two-second pre/post decision-sampled queue median falls from 290 to 221, with 126 drops after the switch. Admissions are almost unchanged (161 to 162), but eventual on-time completions among these admitted cohorts rise from 0 to 120. This is an association across different requests, not proof that switching caused the improvement.
- DEFER is common even in FCFS: 181,049 to 187,007 defer decisions per replay. It is also the implementation's capacity-backoff action. Raw defer counts cannot be interpreted as purely discretionary DQN waiting.

Across learned-switching replays, 97.84% to 99.58% of failed requests were either explicitly dropped or already past the five-second SLO when admitted. Most failures were therefore determined before a backend response could rescue them. Client backpressure can itself reflect backend throughput limits; this does not isolate the original bottleneck.

## Learned switching versus FCFS

Queue peaks are reconstructed at decision events. Wait is arrival-to-admission-decision time, excluding the subsequent HTTP/backend round trip. DQN time share covers the interval from episode start through the last dispatch/drop decision, including admission work after the arrival horizon, but excluding final inference-only drain.

| Seed | Learned / FCFS attainment | Switches | DQN time share | Queue peak, learned / FCFS | P95 admission wait, learned / FCFS | Learned drops, already late / total |
| --- | --- | ---: | ---: | --- | --- | --- |
| 7 | 11.74% / 19.96% | 23 | 84.68% | 3047 / 1319 | 47.21 s / 15.13 s | 521 / 521 |
| 17 | 23.98% / 15.29% | 54 | 42.10% | 1598 / 1226 | 19.27 s / 14.06 s | 330 / 521 |
| 27 | 31.59% / 13.42% | 32 | 25.83% | 912 / 1453 | 11.07 s / 16.37 s | 65 / 428 |
| 37 | 12.83% / 19.31% | 0 | 0.00% | 1519 / 1399 | 17.80 s / 15.99 s | 0 / 0 |
| 47 | 8.67% / 12.27% | 17 | 69.26% | 2336 / 1436 | 31.89 s / 17.19 s | 427 / 521 |
| 57 | 15.83% / 15.76% | 2 | 1.72% | 1557 / 1333 | 18.00 s / 15.25 s | 0 / 12 |

## Specific switch windows

Each window is two seconds. The switch decision belongs to the after window: `[t-2,t)` and `[t,t+2)`. Queue values are medians over recorded decisions, not time-weighted means. Admission outcomes follow those requests to completion, rather than counting completions occurring inside the two-second window.

| Seed / policy / direction / time | Queue median before / after | DEFER decisions before / after | Drops before / after | Admissions before / after | Eventually on-time among admitted, before / after |
| --- | --- | --- | --- | --- | --- |
| 17 / burst / fcfs_to_dqn / 37.376 s | 290.0 / 221.0 | 1623 / 1828 | 0 / 126 | 161 / 162 | 0 / 120 |
| 27 / learned / fcfs_to_dqn / 27.758 s | 447.0 / 451.0 | 3173 / 3050 | 0 / 32 | 171 / 176 | 57 / 64 |
| 47 / learned / fcfs_to_dqn / 60.638 s | 927 / 983.0 | 2757 / 2649 | 0 / 0 | 162 / 159 | 0 / 0 |
| 57 / learned / dqn_to_fcfs / 2.501 s | 50.5 / 83 | 319 / 690 | 11 / 0 | 148 / 159 | 148 / 159 |

## How to interpret DEFER and DROP

- Each DEFER makes the candidate ineligible for at least 0.25 seconds. Twenty deferrals use at least the entire five-second SLO, even before inference. Capacity waiting can continue afterward without additional recorded DEFER decisions.
- Seed 47 learned switching has 8,802 requests reaching 20 deferrals; its paired FCFS replay has 8,710. Counts alone do not explain the performance gap. Queue-age distributions and backend round trips also matter.
- Drops remove requests before backend submission and always fail attainment. A request admitted after its deadline cannot become on-time. Both late admissions and late drops are retained in the CSV rather than hidden.
- A two-second minimum dwell prevents instantaneous toggling but does not establish that two seconds is a good setting. Do not tune the dwell or thresholds on this already inspected cohort.

## Limits and next measurement

Queue size at each action is reconstructed exactly from recorded cumulative arrivals minus prior ADMIT and DROP actions. Client/server in-flight occupancy, action feasibility masks, full observation vectors, and selector CPU timings were not recorded. Therefore we cannot separate capacity-forced DEFER from discretionary DEFER, reconstruct the internal vLLM queue, or attribute timing changes causally to a switch.

Switch windows can overlap and are selected by the policy, not randomized. Before/after cohorts contain different requests. The seed-37 result is particularly strong evidence that a loss against FCFS need not be a switching mistake. Repeat frozen checkpoints with randomized policy order; record queue age, exact active-request count and mask, selected mode, selector latency, and whether DEFER was chosen while ADMIT was feasible.

## Reproduce the offline diagnostic

Full per-request archives must first be extracted into the run folders below. Git retains compact evidence, not these raw logs; `provenance.json` lists the 24 exact source-file SHA-256 hashes. Use a fresh output directory. No GPU or cloud credentials are required.

```bash
python -m experiments.analyze_real_switching --runs results/real-training-seeds17-27-recovery-20261128 results/real-training-seeds37-47-20261130 results/real-training-seed57-20261130 --output results/runs/real-switching-diagnostics
python -m pytest tests/test_real_switching_diagnostics.py -q
```

- `policy-diagnostics.csv`: all 24 policy-level queue, wait, defer, drop and mode summaries.
- `switch-windows.csv`: all 164 transitions with pre/post observations, including incomplete startup/end windows.
- `provenance.json`: source hashes, window size, included seeds and limitations.

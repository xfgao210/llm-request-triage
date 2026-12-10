# Final six-seed real-backend results

Completed seeds: **7, 17, 27, 37, 47, 57**. This report supersedes the earlier three-seed performance conclusion; that report is retained as a historical snapshot.

Learned switching has only a small mean attainment advantage over FCFS (**17.44% vs 16.00%, +1.44 percentage points**) and worse mean P95 latency (**24.62 s vs 16.07 s**). It wins clearly for seeds 17/27, is nearly tied for 57, and loses for 7/37/47. Burst switching averages 6.49%. These results do not demonstrate a stable advantage for dynamic switching.

## Primary 8x results

| Policy | Mean attainment | Sample SD | Mean paired gain vs FCFS | Mean per-seed P95 |
| --- | ---: | ---: | ---: | ---: |
| FCFS | 16.00% | 3.09 pp | +0.00 pp | 16.07 s |
| Admission DQN | 8.11% | 8.07 pp | -7.89 pp | 48.01 s |
| Burst switching | 6.49% | 9.69 pp | -9.51 pp | 16.90 s |
| Learned switching | 17.44% | 8.67 pp | +1.44 pp | 24.62 s |

| Seed | FCFS | Admission DQN | Burst switching | Learned switching |
| --- | ---: | ---: | ---: | ---: |
| 7 | 19.96% | 10.97% | 0.93% | 11.74% |
| 17 | 15.29% | 22.30% | 25.88% | 23.98% |
| 27 | 13.42% | 1.72% | 1.70% | 31.59% |
| 37 | 19.31% | 1.68% | 1.73% | 12.83% |
| 47 | 12.27% | 9.52% | 6.37% | 8.67% |
| 57 | 15.76% | 2.47% | 2.34% | 15.83% |

![Every seed and the aggregate means](comparison-8x.png)

Each replay has 10,435 requests from the same previously inspected 900-second peak-heavy cohort, compressed to 112.5 seconds at 8x. Input/output lengths and the five-second completion SLO remain fixed. Attainment counts drops as failures. All 48 primary test records (six seeds, four policies, two loads) have zero request errors. Sample SD describes variation across these sequential evaluations, not a confidence interval. Mean P95 is an average of P95 values, not a pooled percentile.

## Native timing

| Policy | Mean attainment at 1x |
| --- | ---: |
| FCFS | 100.00% |
| Admission DQN | 97.88% |
| Burst switching | 99.17% |
| Learned switching | 99.56% |

## Provenance and interpretation

- Hardware/model: V100-SXM2-16GB, pinned Qwen2.5-0.5B-Instruct, vLLM 0.8.5 V0, Torch 2.6.0/CUDA 12.4, FP16, 32 concurrent requests. Qwen weights are frozen. Admission DQN and the learned selector train on the CPU for 18/12 episodes with validation-selected checkpoints.
- The new seeds 37/47 were fixed before their outcomes, and seed 57 was requested while that campaign was running. Their configuration was unchanged; all outcomes are included. This is an exploratory extension on an already inspected cohort, not a new holdout.
- Primary seed-7 8x values are the predeclared fresh transport-confirmation replay, replacing its historical four scores regardless of outcome. Its earlier 61.18% burst score did not reproduce (fresh: 0.93%). Historical values remain in summary.json.
- Seeds 7/17 trained with older client keepalive; 27/37/47/57 used the stabilized setting. All primary 8x evaluations use one-second idle keepalive. Seed 7 native results retain the earlier transport setting. Campaign and wall-clock timing effects remain confounded with seed.
- Client-side admission controls ADMIT/DEFER/DROP and FCFS/DQN mode selection. vLLM internal scheduling remains FCFS. Synthetic token prompts preserve lengths but do not evaluate answer quality or larger-model production behavior.
- The queue diagnostic inspected 24 primary 8x request logs and 164 mode transitions. Late drops and large admission waits are common. Seed 37 learned switching never selects DQN yet still differs from standalone FCFS; overhead and replay timing need measurement. See [diagnostics](../real-switching-diagnostics-20261202/README.md).

## Reproduce and inspect

Use the [executed notebook](../../notebooks/dynamic_switching_results.ipynb) for saved-result analysis and the [reproduction kit](../../repro/real-backend-seed7/README.md) with `--six-seeds` for the current portable plan and twelve selected checkpoints. Historical three-seed artifacts remain available with `--complete`. The supplied Docker recipe has not been built or GPU-validated; successful cloud experiments used VM environments.

Raw request logs stay in local checksummed archives; Git contains compact summaries, episode records, provenance, plans and checkpoints. Source runs: original seed 7; recovered seeds 17/27; November 30 seeds 37/47; and the separate seed-57 continuation.

New campaign archives (SHA-256):

- Seeds 37/47: `1ad41f122e77a33352e40a044b439ac98afdf2ec4d8b7661ab749112937286af`.
- Seed 57: `b3890f9224e3fb3f57519bc3e9ff7f6052315fb68f12c2a5905c4f0dc17fa285`.

Both archives were verified locally. The controller completed its cleanup sequence; actual billed cost has not been verified.

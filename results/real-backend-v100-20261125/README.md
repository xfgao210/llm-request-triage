# Real backend baseline on V100

On November 25, 2026 (New York time), the streaming probe ran successfully
on a GCP Tesla V100-SXM2-16GB using Qwen/Qwen2.5-0.5B-Instruct.
All 420 measured requests completed successfully. One warmup request is excluded.

| Offered requests/s | Requests | Errors | P50 latency (ms) | P95 latency (ms) | P95 TTFT (ms) |
| --- | --- | --- | --- | --- | --- |
| 2 | 20 | 0 | 568 | 633 | 58 |
| 8 | 80 | 0 | 709 | 855 | 57 |
| 32 | 320 | 0 | 1182 | 1629 | 665 |

Each phase offered traffic for 10 seconds and then drained outstanding requests.
The prompt was identical synthetic text, with 32 forced output tokens and EOS
ignored. These rates are requests per second, not BurstGPT traffic multipliers.
Latency and TTFT include client launch lag, which stayed below 2.2 ms.

This confirms real GPU inference and streaming measurement work. It does not
establish sustained capacity or compare FCFS, DQN, or dynamic switching. The
small model, repeated prompt, short runs, and single trial per rate limit how
far these results generalize. Compare policies with the original trace next.

Environment: proprietary driver 580.178.04, PyTorch 2.6.0+cu124, vLLM 0.8.5
V0 engine, XFormers attention, FP16, eager execution, maximum 32 sequences,
2048-token context, GPU memory utilization 0.70. Model and tokenizer revision:
`7ae557604adf67be50417f59c2c2f167def9a775`.

CPU preflight prepared the driver, Python environment, and model before the GPU
was allocated. The GPU VM ran for about four minutes and was stopped after the
probe. A fixed cloud deadline capped the entire run at one hour.
After saving the results locally, the temporary VM, boot disk, NAT/router,
and task SSH metadata entry were removed. Final project resource counts were
zero for instances, disks, routers, and addresses.

Files: `probe.json` contains every request, warmup, and backend metrics;
`summary.csv` contains phase summaries; `hardware.txt` and `packages.txt`
record the actual environment. Cloud audit logs are retained locally under
`tmp/gcp-audit/backend-success-20261125.tar.xz`.

# Partial real-backend training run

This run did not finish the planned three-seed study. Seed 7 completed eight
training episodes and one validation round (three windows), then stopped during
training episode 9. Seeds 17/27, selector training, and frozen policy comparisons
were not reached. These results do not demonstrate a dynamic-switching benefit.

The failing cohort was training window 2953 at 8x: 1,735 requests in 37.5 arrival
seconds, with mean input/output lengths 374.50/22.50 tokens and maximum output
207 tokens. Its outcomes were 1,585 completions, 64 client request timeouts, and
86 policy drops. All requests remain in the denominator. On-time attainment was
12.45%; draining the episode took about 1,659 seconds. Request timeout duration
was 600 seconds from submission; arrival-based latency also includes local queue
waiting and can exceed that timeout.

The model checkpoint saved after episode 8 is `dqn-seed7-latest.npz`; the
validation-selected checkpoint after episode 6 is `dqn-seed7-best.npz`. Failed
episode 9 updated the in-memory model but was not saved as a new checkpoint.
The failing episode reported zero KV preemptions. No GPU crash is established
by the timeout records alone. Request logging through the startup-script output
path is under investigation; a separate bounded diagnostic disables request and
HTTP access logs. Its results must not overwrite or be pooled with this run.

`summary.csv` and `episodes.jsonl` retain episode summaries; individual episode
JSON files retain request outcomes and actions. `status.json` explicitly records
`completed: false`. `config.json`, `hardware.txt`, and `packages.txt` record the
cloud setup and actual environment. `goodput_rps` is cohort on-time completions
divided by arrival horizon, including drain; it is not an in-window rate.

The full archive was recovered from the private result bucket and verified
locally as SHA-256:
`2ed2aae3f5b8826bbdea427b53a0b476140d51496e410ffc33d65fbb8a7efa05`.

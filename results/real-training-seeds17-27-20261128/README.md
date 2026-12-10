# Partial continuation: seed 17 completed, seed 27 stopped

This run stopped during seed 27's tenth DQN training episode after one
`ServerDisconnectedError`. Seed 17 had already completed all 18 DQN and 12
selector training episodes and validation checkpoint selection without errors.
Neither seed completed frozen evaluation in this run. Do not report this folder
as a completed two-seed comparison.

The failing request was `115977`, at 171 seconds in training window 1514 at
native arrival timing. It disconnected about 2 ms after submission, before a
first token or usage record. The other 203 admitted requests completed without
errors. Several pooled connections had completed about five seconds earlier,
consistent with a race against [vLLM 0.8.5's five-second HTTP keepalive timeout](https://github.com/vllm-project/vllm/blob/v0.8.5/vllm/entrypoints/openai/api_server.py#L93);
this timing supports the diagnosis but is not a server-side connection trace.

The complete archive was saved and checksum-verified locally:
`b6ee12865039f999ac2068be77e10a64403f261030689da9499afbf1bbd3d561`.
The VM and its boot disk were deleted. A subsequent attempt retains seed 17's
selected weights, discards all partial seed-27 training, and trains seed 27
from scratch. Its client idle keepalive is shortened from 15 to 1 second, below
the server timeout. No automatic generation retries are added. This transport
change must be disclosed alongside comparisons with the earlier seed-7 run.

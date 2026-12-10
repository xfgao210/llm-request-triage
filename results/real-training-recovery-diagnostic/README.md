# Bounded backend recovery diagnostic

Both replays used the original failed training cohort: window 2953, 1,735
requests, complete input/output lengths, 8x timing and a 37.5-second arrival
horizon. The server was restarted with request logging disabled and Uvicorn
access logging reduced to warnings. The underlying model/serving limits stayed
fixed.

| Diagnostic | Elapsed including drain | Request errors |
| --- | ---: | ---: |
| Online admission DQN | 58.58 s | 0 |
| FCFS | 59.62 s | 0 |

The original failed episode took 1,658.95 seconds and recorded 64 client
timeouts. The recovery results support investigating the verbose startup-script
logging path. They do not isolate logging as the only cause: the server was
also restarted and the online learner state was reinitialized.

The diagnostic DQN loaded episode-8 weights, reset optimizer/replay/RNG state,
and continued online learning with exploration. It performed 5,983 updates,
averaging 0.610 ms each (maximum 8.787 ms). These update timings do not show
long learner stalls, but do not profile every part of the client loop.

This is not a frozen policy comparison. Its DQN attainment (37.12%) and FCFS
attainment (39.54%) must not be presented as a final scheduling result or a
dynamic-switching improvement. No learned selector was evaluated here.

`recovery-diagnostic.json` contains all request outcomes and actions. The
backend log and diagnostic were saved locally in
`tmp/gcp-audit/recovery-backend-audit-20261126.tar.gz`, verified as SHA-256
`f15c1ed569e2cd9d71988e81412c827d1aa06cee3c6ce04aca85fd02342c0a89`.

A separate fresh seed-7 run was started afterward, with the original absolute
deadline retained. It does not reuse the diagnostic learner weights.

"""Print original frozen evaluation summaries, or summaries from a new replay."""
import argparse
import json
from pathlib import Path


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--episodes', type=Path, default=Path(__file__).resolve().parent /
                   'artifacts/episodes.jsonl')
    args = p.parse_args()
    rows = [json.loads(line) for line in args.episodes.read_text().splitlines() if line.strip()]
    print('multiplier policy      on_time/arrivals attainment p95_latency_s errors drops')
    for r in rows:
        if r['stage'] == 'frozen_test':
            latency = 'NA' if r['p95_latency_s'] is None else f"{r['p95_latency_s']:.3f}"
            print(f"{r['multiplier']:>9}x {r['policy']:<11} {r['on_time']:>5}/{r['arrivals']:<5} "
                  f"{r['attainment']:>9.2%} {latency:>13} {r['errors']:>6} {r['drops']:>5}")

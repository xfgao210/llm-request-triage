"""Inspect final six-seed results, historical seed 7, or a new replay offline."""
import argparse
import json
from pathlib import Path


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    selection = p.add_mutually_exclusive_group()
    selection.add_argument('--episodes', type=Path, help='Episode JSONL from a new or historical replay')
    selection.add_argument('--six-seeds', action='store_true', help='Show the final six-seed aggregate')
    args = p.parse_args(argv)
    artifacts = Path(__file__).resolve().parent / 'artifacts'
    if args.six_seeds:
        report = json.loads((artifacts / 'six-seeds/summary.json').read_text())
        print('FINAL SIX-SEED STUDY: sample SD across sequential seed runs; not a confidence interval.')
        print('multiplier policy      attainment mean (SD pp) paired gain pp mean p95 latency s')
        for r in report['summary']:
            print(f"{r['multiplier']:>9}x {r['policy']:<11} "
                  f"{r['attainment_mean_pct']:>7.2f}% ({r['attainment_sample_std_pct']:.2f}) "
                  f"{r['paired_gain_vs_fcfs_mean_pp']:>14.2f} {r['p95_latency_mean_s']:>18.3f}")
        return
    if args.episodes is None:
        print('HISTORICAL SEED 7 ONLY: superseded; use --six-seeds for the final study.')
    source = args.episodes or artifacts / 'episodes.jsonl'
    rows = [json.loads(line) for line in source.read_text().splitlines() if line.strip()]
    print('multiplier policy      on_time/arrivals attainment p95_latency_s errors drops')
    for r in rows:
        if r['stage'] == 'frozen_test':
            latency = 'NA' if r['p95_latency_s'] is None else f"{r['p95_latency_s']:.3f}"
            print(f"{r['multiplier']:>9}x {r['policy']:<11} {r['on_time']:>5}/{r['arrivals']:<5} "
                  f"{r['attainment']:>9.2%} {latency:>13} {r['errors']:>6} {r['drops']:>5}")


if __name__ == '__main__':
    main()

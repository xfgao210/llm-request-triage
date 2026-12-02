"""Combine complete, protocol-matched real-backend runs without pooling seeds."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics


POLICIES = ('fcfs', 'dqn', 'burst', 'learned')


def summarize(runs, expected_seeds):
    all_rows, seen_seeds, protocol_hash = [], set(), None
    confirmations = []
    for root in runs:
        plan = json.loads((root/'plan.json').read_text())
        status = json.loads((root/'results/status.json').read_text())
        if not status.get('completed'):
            raise ValueError(f'Incomplete run: {root}')
        protocol = {k:v for k,v in plan.items() if k not in ('seeds', 'recovery', 'continuation')}
        digest = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
        if protocol_hash is not None and digest != protocol_hash:
            raise ValueError(f'Protocol mismatch: {root}')
        protocol_hash = digest
        rows = [json.loads(x) for x in (root/'results/episodes.jsonl').read_text().splitlines() if x.strip()]
        if any(r['errors'] for r in rows):
            raise ValueError(f'Request errors in run: {root}')
        if plan.get('continuation', {}).get('confirm_seed7_8x'):
            confirmations.extend(r for r in rows if r['stage']=='transport_confirmation')
        for seed in plan['seeds']:
            if seed in seen_seeds:
                raise ValueError(f'Duplicate seed: {seed}')
            seen_seeds.add(seed)
            for stage, count in [('train_dqn', plan['dqn_episodes']),
                                 ('train_selector', plan['selector_episodes'])]:
                selected = [r for r in rows if r['seed'] == seed and r['stage'] == stage]
                if sorted(r['episode'] for r in selected) != list(range(1, count+1)):
                    raise ValueError(f'Incomplete {stage} for seed {seed}')
            for case in (c for c in plan['cases'] if c['split'] == 'test'):
                for multiplier in plan['evaluation_multipliers']:
                    for policy in POLICIES:
                        selected = [r for r in rows if r['seed'] == seed and
                            r['stage'] == 'frozen_test' and r['window'] == case['window'] and
                            r['multiplier'] == multiplier and r['policy'] == policy]
                        if len(selected) != 1 or selected[0]['arrivals'] != len(case['requests']):
                            raise ValueError(f'Missing or duplicate paired test for seed {seed}')
                        all_rows.append(selected[0])
    if seen_seeds != set(expected_seeds):
        raise ValueError(f'Expected seeds {expected_seeds}; found {sorted(seen_seeds)}')
    historical_seed7_8x = []
    if confirmations:
        old = [r for r in all_rows if r['seed']==7 and r['multiplier']==8]
        expected = {(r['window'],r['policy']):r['arrivals'] for r in old}
        actual = {(r['window'],r['policy']):r['arrivals'] for r in confirmations}
        if (len(confirmations)!=len(expected) or actual!=expected or
                any(r['seed']!=7 or r['multiplier']!=8 or r['learning_updates'] for r in confirmations)):
            raise ValueError('Incomplete or invalid fresh seed-7 transport confirmation')
        historical_seed7_8x = old
        all_rows = [r for r in all_rows if not (r['seed']==7 and r['multiplier']==8)] + confirmations
    summary = []
    groups = sorted({(r['window'], r['multiplier']) for r in all_rows})
    for window, multiplier in groups:
        baseline = {r['seed']:r for r in all_rows if r['window'] == window and
                    r['multiplier'] == multiplier and r['policy'] == 'fcfs'}
        for policy in POLICIES:
            group = [r for r in all_rows if (r['window'], r['multiplier'], r['policy']) ==
                     (window, multiplier, policy)]
            scores = [100*r['attainment'] for r in group]
            paired = [100*(r['attainment']-baseline[r['seed']]['attainment']) for r in group]
            summary.append(dict(window=window, multiplier=multiplier, policy=policy,
                seeds=len(group), attainment_mean_pct=statistics.mean(scores),
                attainment_sample_std_pct=statistics.stdev(scores) if len(scores)>1 else None,
                paired_gain_vs_fcfs_mean_pp=statistics.mean(paired),
                p95_latency_mean_s=statistics.mean(r['p95_latency_s'] for r in group)))
    return dict(seeds=sorted(seen_seeds), protocol_sha256=protocol_hash, per_seed=all_rows,
                summary=summary, historical_seed7_8x=historical_seed7_8x,
                seed7_8x_source='fresh transport confirmation' if confirmations else 'original run',
                caveat='Previously inspected cohort; wall-clock timings; no fresh holdout.')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs', type=Path, nargs='+', required=True)
    p.add_argument('--expected-seeds', type=int, nargs='+', default=[7, 17, 27])
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    report = summarize(args.runs, args.expected_seeds)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/'summary.json').write_text(json.dumps(report, indent=2)+'\n')
    with (args.output/'summary.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(report['summary'][0]))
        writer.writeheader()
        writer.writerows(report['summary'])
    print(json.dumps(report['summary'], indent=2))

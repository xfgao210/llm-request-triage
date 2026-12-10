"""Offline queue/defer/drop diagnostics from complete real-backend request logs.

Queue size is reconstructed at decision events from recorded arrivals minus prior
admissions and drops. These are associations, not counterfactual switch effects.
No inference requests, training, or cloud resources are started.
"""
import argparse
from bisect import bisect_left
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics


def percentile(values, fraction):
    values = sorted(values)
    return values[max(0, math.ceil(len(values) * fraction) - 1)] if values else None


def analyze(record, window_s=2.):
    if window_s <= 0:
        raise ValueError('Window must be positive')
    requests = {r['request_id']: r for r in record['rows']}
    if len(requests) != record['arrivals'] or record['errors']:
        raise ValueError('Require complete, error-free request accounting')
    decisions = record['decisions']
    deferred, events, switches = Counter(), [], []
    counts = Counter()
    admitted = dropped = 0
    mode, last_stamp, dqn_duration = 0, 0., 0.
    admission_waits, dropped_waits = [], []
    # Hybrid learning_action is the selected mode; fixed-policy learning_action
    # is an admission action and must never be interpreted as a mode.
    hybrid = record['policy'] in ('burst', 'learned')
    for d in decisions:
        stamp, action, rid = d['time_s'], d['action'], d['request_id']
        if stamp < last_stamp or d['drops_before'] != dropped:
            raise ValueError('Inconsistent decision ordering or drop accounting')
        new_mode = d['learning_action'] if hybrid else int(record['policy'] == 'dqn')
        if hybrid:
            dqn_duration += (stamp - last_stamp) * mode
        queue = d['arrivals'] - admitted - dropped
        if queue < 1 or new_mode not in (0, 1) or action not in (0, 1, 2):
            raise ValueError('Invalid reconstructed queue, mode, or action')
        wait = stamp - requests[rid]['arrival_s']
        event = dict(time_s=stamp, action=action, mode=new_mode, queue_before=queue,
                     candidate_wait_s=wait, request_id=rid)
        events.append(event)
        if hybrid and new_mode != mode:
            switches.append(dict(index=len(events)-1, time_s=stamp,
                                 direction='fcfs_to_dqn' if new_mode else 'dqn_to_fcfs',
                                 queue_before=queue, candidate_wait_s=wait))
        counts[(new_mode, action)] += 1
        if action == 0:
            admitted += 1
            admission_waits.append(wait)
        elif action == 1:
            deferred[rid] += 1
        else:
            dropped += 1
            dropped_waits.append(wait)
        last_stamp, mode = stamp, new_mode
    if admitted + dropped != len(requests) or dropped != record['drops']:
        raise ValueError('Decisions do not account for every request')
    summary = dict(seed=record['seed'], policy=record['policy'], arrivals=record['arrivals'],
                   attainment_pct=100*record['attainment'], drops=dropped,
                   defer_decisions=sum(deferred.values()), deferred_requests=len(deferred),
                   requests_with_20_defers=sum(n >= 20 for n in deferred.values()),
                   admitted_after_slo=sum(w > 5 for w in admission_waits),
                   admission_wait_median_s=statistics.median(admission_waits),
                   admission_wait_p95_s=percentile(admission_waits, .95),
                   drop_wait_median_s=statistics.median(dropped_waits) if dropped_waits else None,
                   drops_after_slo=sum(w > 5 for w in dropped_waits),
                   queue_at_decision_median=statistics.median(e['queue_before'] for e in events),
                   queue_at_decision_max=max(e['queue_before'] for e in events),
                   switches=len(switches),
                   dqn_mode_fraction_admission_period=dqn_duration/last_stamp if hybrid and last_stamp else None,
                   dqn_mode_admissions=counts[(1, 0)], dqn_mode_defers=counts[(1, 1)],
                   dqn_mode_drops=counts[(1, 2)], fcfs_mode_admissions=counts[(0, 0)],
                   fcfs_mode_defers=counts[(0, 1)], fcfs_mode_drops=counts[(0, 2)],
                   p95_latency_s=record['p95_latency_s'])
    times = [e['time_s'] for e in events]
    windows = []
    for switch in switches:
        stamp = switch['time_s']
        result = dict(seed=record['seed'], policy=record['policy'], **switch)
        for label, start, stop in [('before', stamp-window_s, stamp),
                                   ('after', stamp, stamp+window_s)]:
            subset = events[bisect_left(times, start):bisect_left(times, stop)]
            admissions = [e for e in subset if e['action'] == 0]
            result.update({label+'_decisions':len(subset),
                           label+'_queue_median':statistics.median(e['queue_before'] for e in subset) if subset else None,
                           label+'_queue_max':max((e['queue_before'] for e in subset), default=None),
                           label+'_admissions':len(admissions),
                           label+'_defers':sum(e['action'] == 1 for e in subset),
                           label+'_drops':sum(e['action'] == 2 for e in subset),
                           label+'_admitted_after_slo':sum(e['candidate_wait_s'] > 5 for e in admissions),
                           label+'_admitted_on_time':sum(requests[e['request_id']]['on_time'] for e in admissions),
                           label+'_window_complete':start >= 0 and stop <= times[-1]})
        windows.append(result)
    return summary, windows


def write_csv(path, rows):
    if not rows:
        return
    with path.open('w', newline='', encoding='utf8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--window-s', type=float, default=2.)
    args = parser.parse_args()
    summaries, windows, sources = [], [], []
    for root in args.runs:
        status = json.loads((root/'results/status.json').read_text())
        if not status.get('completed'):
            raise ValueError('Run is incomplete: '+str(root))
        plan = json.loads((root/'plan.json').read_text())
        if plan['slo_s'] != 5 or plan.get('max_defers', 20) != 20:
            raise ValueError('Diagnostics assume the recorded 5-second SLO / 20-defer protocol')
        for path in sorted((root/'results').glob('*.json')):
            if '-frozen_test-' not in path.name and '-transport_confirmation-' not in path.name:
                continue
            data = path.read_bytes()
            record = json.loads(data)
            if record['multiplier'] != 8:
                continue
            summary, changes = analyze(record, args.window_s)
            summaries.append(summary)
            windows.extend(changes)
            sources.append(dict(path=path.as_posix(), sha256=hashlib.sha256(data).hexdigest()))
    pairs = [(r['seed'], r['policy']) for r in summaries]
    if len(pairs) != len(set(pairs)):
        raise ValueError('Duplicate seed-policy records; select only the primary replays')
    seeds = sorted({s for s, _ in pairs})
    if set(pairs) != {(s,p) for s in seeds for p in ['fcfs','dqn','burst','learned']}:
        raise ValueError('Require all four policies for every seed')
    args.output.mkdir(parents=True, exist_ok=False)
    write_csv(args.output/'policy-diagnostics.csv', sorted(summaries, key=lambda r:(r['seed'], r['policy'])))
    write_csv(args.output/'switch-windows.csv', windows)
    (args.output/'provenance.json').write_text(json.dumps(dict(
        window_s=args.window_s, multiplier=8, seeds=seeds, sources=sources,
        caveat='Decision-sampled client queue; overlapping descriptive windows; no causal switch effect. '
               'DEFER includes capacity backoff. Server queue and action feasibility masks were not logged.'), indent=2)+'\n')
    print(json.dumps(dict(seeds=seeds, policies=len(summaries), switches=len(windows))))


if __name__ == '__main__':
    main()

"""Check that the shipped dashboard matches the completed study, without a GPU."""
import json
import math
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]


def check():
    data = json.loads((ROOT/'dashboard/data.json').read_text())
    source = json.loads((ROOT/'results/real-training-six-seeds-20261130/summary.json').read_text())
    assert data['records'] == source['per_seed']
    assert data['summary'] == source['summary']
    assert data['seeds'] == [7,17,27,37,47,57]
    assert len(data['records']) == 48
    assert len(data['switches']) == 164
    for load in (1, 8):
        rows = [r for r in data['records'] if r['multiplier'] == load]
        baseline = {r['seed']:r for r in rows if r['policy'] == 'fcfs'}
        for policy in ('fcfs','dqn','burst','learned'):
            selected = [r for r in rows if r['policy'] == policy]
            aggregate = next(r for r in data['summary'] if r['multiplier'] == load and r['policy'] == policy)
            assert len(selected) == 6
            assert math.isclose(statistics.mean(r['attainment']*100 for r in selected), aggregate['attainment_mean_pct'])
            gain = statistics.mean((r['attainment']-baseline[r['seed']]['attainment'])*100 for r in selected)
            assert math.isclose(gain, aggregate['paired_gain_vs_fcfs_mean_pp'], abs_tol=1e-10)
            for r in selected:
                assert r['arrivals'] == 10435 and r['errors'] == 0
                assert r['completed'] + r['drops'] == r['arrivals']
                if load == 8:
                    samples = data['traces'][f"{r['seed']}-{policy}"]['samples']
                    last = samples[-1]
                    assert last[1] == 0 and last[2] == r['arrivals']
                    assert last[3] == r['completed'] == last[4]
                    assert last[5] == r['on_time'] and last[6] == r['drops']
                    for a,b in zip(samples,samples[1:]):
                        assert b[0] == a[0]+1
                        assert all(b[i] >= a[i] for i in (2,3,4,5,6,7))
    print('PASS: 48 test records, 24 replay traces, 164 transitions; all aggregates and final counters match.')


if __name__ == '__main__':
    check()

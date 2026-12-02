import json

import pytest

from experiments.summarize_real_backend import summarize, POLICIES


def save_run(tmp_path, seed, on_time):
    root = tmp_path/str(seed)
    (root/'results').mkdir(parents=True)
    plan = dict(seeds=[seed], dqn_episodes=1, selector_episodes=1,
                evaluation_multipliers=[8], slo_s=5, cases=[dict(
                    split='test', window='peak', requests=[{}, {}, {}, {}])])
    (root/'plan.json').write_text(json.dumps(plan))
    (root/'results/status.json').write_text(json.dumps(dict(completed=True)))
    rows = [dict(seed=seed, stage=stage, episode=1, errors=0)
            for stage in ('train_dqn', 'train_selector')]
    rows += [dict(seed=seed, stage='frozen_test', policy=policy, window='peak',
                  multiplier=8, arrivals=4, errors=0,
                  attainment=(1 if policy == 'fcfs' else on_time)/4,
                  p95_latency_s=2.) for policy in POLICIES]
    (root/'results/episodes.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    return root


def test_seed_statistics_and_paired_gains(tmp_path):
    roots = [save_run(tmp_path, seed, value) for seed, value in [(7, 2), (17, 3), (27, 4)]]
    report = summarize(roots, [7, 17, 27])
    burst = next(r for r in report['summary'] if r['policy'] == 'burst')
    assert burst['attainment_mean_pct'] == 75.
    assert burst['attainment_sample_std_pct'] == 25.
    assert burst['paired_gain_vs_fcfs_mean_pp'] == 50.
    with pytest.raises(ValueError, match='Duplicate seed'):
        summarize(roots+[roots[0]], [7, 17, 27])
    with pytest.raises(ValueError, match='Expected seeds'):
        summarize(roots[:1], [7, 17, 27])


def test_reject_incomplete_or_changed_protocol(tmp_path):
    first = save_run(tmp_path, 7, 2)
    second = save_run(tmp_path, 17, 3)
    plan = json.loads((second/'plan.json').read_text())
    plan['slo_s'] = 6
    (second/'plan.json').write_text(json.dumps(plan))
    with pytest.raises(ValueError, match='Protocol mismatch'):
        summarize([first, second], [7, 17])
    (first/'results/status.json').write_text(json.dumps(dict(completed=False)))
    with pytest.raises(ValueError, match='Incomplete run'):
        summarize([first], [7])


def test_fresh_seed7_confirmation_replaces_all_original_8x_scores(tmp_path):
    roots=[save_run(tmp_path,seed,value) for seed,value in [(7,2),(17,3),(27,4)]]
    source=roots[-1]
    plan=json.loads((source/'plan.json').read_text())
    plan['continuation']={'confirm_seed7_8x':{'path':'inherited/seed7'}}
    (source/'plan.json').write_text(json.dumps(plan))
    rows=[json.loads(x) for x in (source/'results/episodes.jsonl').read_text().splitlines()]
    checks=[dict(r,seed=7,stage='transport_confirmation',learning_updates=0,
                 attainment=.25 if r['policy']=='fcfs' else .75)
            for r in rows if r['stage']=='frozen_test']
    with (source/'results/episodes.jsonl').open('a') as f:
        f.write(''.join(json.dumps(r)+'\n' for r in checks))
    report=summarize(roots,[7,17,27])
    assert len(report['historical_seed7_8x'])==4
    assert report['seed7_8x_source']=='fresh transport confirmation'
    burst=next(r for r in report['summary'] if r['policy']=='burst')
    assert burst['attainment_mean_pct']==pytest.approx(250/3)

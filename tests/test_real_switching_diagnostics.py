import pytest

from experiments.analyze_real_switching import analyze


def sample():
    rows = [dict(request_id=str(i), arrival_s=0., on_time=i != 1) for i in range(20)]
    actions = [(0., '0', 1, 1), (.25, '0', 0, 1), (2., '1', 1, 0),
               (4.1, '1', 2, 1)]
    actions += [(4.2+i*.001, str(i), 0, 1) for i in range(2, 20)]
    decisions = []
    drops = 0
    for stamp, rid, action, mode in actions:
        decisions.append(dict(time_s=stamp, request_id=rid, action=action,
                              learning_action=mode, arrivals=20, drops_before=drops))
        drops += int(action == 2)
    return dict(rows=rows, decisions=decisions, policy='learned', seed=7,
                arrivals=20, drops=1, errors=0, attainment=.95, p95_latency_s=4.5)


def test_queue_reconstruction_and_half_open_switch_windows():
    summary, changes = analyze(sample())
    assert summary['switches'] == 3
    assert summary['queue_at_decision_max'] == 20
    assert summary['defer_decisions'] == 2
    assert summary['dqn_mode_defers'] == 1
    assert summary['fcfs_mode_defers'] == 1
    assert summary['dqn_mode_drops'] == 1
    assert summary['admitted_after_slo'] == 0
    assert changes[0]['queue_before'] == 20
    assert changes[0]['before_decisions'] == 0
    assert not changes[0]['before_window_complete']
    assert changes[1]['before_decisions'] == 2
    assert changes[1]['before_queue_median'] == 20
    assert changes[1]['after_queue_median'] == 19
    assert changes[1]['after_drops'] == 0  # The drop at 4.1 is outside [2,4).
    assert changes[2]['after_drops'] == 1
    assert changes[2]['after_admissions'] == 18
    assert changes[2]['after_admitted_on_time'] == 18


def test_fixed_policy_learning_actions_are_not_switch_modes():
    data = sample()
    data['policy'] = 'dqn'
    for decision in data['decisions']:
        decision['learning_action'] = decision['action']
    summary, changes = analyze(data)
    assert changes == []
    assert summary['switches'] == 0
    assert summary['dqn_mode_admissions'] == 19
    assert summary['dqn_mode_drops'] == 1
    data['decisions'][-1]['drops_before'] = 0
    with pytest.raises(ValueError, match='accounting'):
        analyze(data)

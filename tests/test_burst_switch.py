from dataclasses import replace
import json

import pytest

from llm_triage.scheduling import BurstSwitchConfig, BurstSwitchScheduler
from llm_triage.simulation import Action, HardwareConfig, Request, ServiceProfile, TriageKernel, simulate


class DropPolicy:
    def decide(self, state):
        return Action.DROP


def snapshot(now):
    kernel = TriageKernel()
    state = kernel.reset([Request("a", 0, 16, 1, 100)])
    return replace(state, now=now)


def test_causal_switch_hysteresis_dwell_and_recovery():
    switch = BurstSwitchScheduler(DropPolicy(), BurstSwitchConfig(min_dwell_s=2))
    for time in range(11):
        switch.observe_arrival(time)
    assert switch.decide(snapshot(10)).action is Action.ADMIT  # warmup
    for time in (11, 11, 11):
        switch.observe_arrival(time)
    assert switch.decide(snapshot(11)).action is Action.DROP
    assert switch.decide(snapshot(12)).action is Action.DROP  # dwell
    assert switch.decide(snapshot(13)).action is Action.ADMIT
    assert [row["mode"] for row in switch.switches] == ["custom", "fcfs"]
    assert switch.switches[0]["recent_rps"] == 3
    assert switch.switches[0]["reference_rps"] == 1


def test_hysteresis_band_and_ordering():
    class Shortest(DropPolicy):
        def priority(self, candidate):
            return candidate.input_tokens

    switch = BurstSwitchScheduler(Shortest(), BurstSwitchConfig(min_dwell_s=0))
    for time in (11, 11, 11):
        switch.observe_arrival(time)
    state = snapshot(11)
    short = replace(state.candidate, request_id="short", input_tokens=1)
    state = replace(state, queue_requests=(state.candidate, short))
    assert switch.decide(state).request_id == "short"
    switch.observe_arrival(12)
    switch.observe_arrival(12)
    switch.decide(replace(state, now=12))
    assert switch.mode == "custom"  # ratio 2 remains above exit


def test_arrival_hook_counts_requests_while_gpu_is_full_and_resets():
    switch = BurstSwitchScheduler(DropPolicy())
    requests = [Request(str(i), i * 0.1, 16, 2, 20) for i in range(5)]
    profile = ServiceProfile(prefill_overhead_s=1, prefill_quadratic_s=0,
                             decode_rate=1, decode_context_s=0)
    hardware = HardwareConfig(max_batch_size=1)
    first = simulate(requests, switch, hardware, profile)
    assert switch.last_arrival_s == 0.4
    assert switch.decisions["fcfs"] == 5
    again = simulate(requests, switch, hardware, profile)
    assert switch.decisions["fcfs"] == 5
    assert first.slo_attainment == again.slo_attainment


def test_reject_future_and_out_of_order_arrivals():
    switch = BurstSwitchScheduler(DropPolicy())
    switch.observe_arrival(2)
    with pytest.raises(ValueError):
        switch.observe_arrival(1)
    with pytest.raises(ValueError):
        switch.decide(snapshot(1))


@pytest.mark.parametrize("options", [{"exit_ratio": 2}, {"recent_window_s": 0},
                                     {"min_dwell_s": -1}, {"min_recent_arrivals": True}])
def test_invalid_config(options):
    with pytest.raises(ValueError):
        BurstSwitchConfig(**options)


def test_queue_guard_holds_after_rate_recovers_and_preserves_original_switch():
    original = BurstSwitchScheduler(DropPolicy())
    guarded = BurstSwitchScheduler(DropPolicy(), exit_queue_threshold=8)
    for switch in (original, guarded):
        for time in range(11):
            switch.observe_arrival(time)
        for time in (11, 11, 11):
            switch.observe_arrival(time)
        switch.decide(replace(snapshot(11), total_waiting_count=100))
        assert switch.mode == "custom"
    # Only one eligible candidate, but 99 more can be in cooldown. A recovered
    # arrival ratio is not sufficient while this total backlog remains high.
    state = replace(snapshot(13), total_waiting_count=100)
    assert original.decide(state).action is Action.ADMIT
    assert guarded.decide(state).action is Action.DROP
    assert guarded.queue_guard_holds == 1
    assert guarded.decide(replace(state, now=14, total_waiting_count=8)).action is Action.ADMIT
    assert guarded.switches[-1]["total_waiting_count"] == 8
    assert guarded.switches[-1]["exit_queue_threshold"] == 8
    assert "total_waiting_count" not in original.switches[-1]  # Legacy trace unchanged.
    guarded.reset_episode()
    assert guarded.queue_guard_holds == 0 and guarded.switches == []


def test_queue_recovery_still_requires_low_ratio_and_minimum_dwell():
    switch = BurstSwitchScheduler(DropPolicy(), exit_queue_threshold=1)
    for time in (11, 11, 11):
        switch.observe_arrival(time)
    state = replace(snapshot(11), total_waiting_count=1)
    switch.decide(state)
    assert switch.mode == "custom"
    switch.decide(replace(state, now=12.1))  # Low ratio, but dwell not met.
    assert switch.mode == "custom"
    for time in (13, 13, 13):
        switch.observe_arrival(time)
    switch.decide(replace(state, now=13))  # Queue low, rate still high.
    assert switch.mode == "custom"
    switch.decide(replace(state, now=14.1))
    assert switch.mode == "fcfs"


@pytest.mark.parametrize("value", [0, -1, True, 1.5])
def test_invalid_queue_recovery_limit(value):
    with pytest.raises(ValueError, match="positive integer"):
        BurstSwitchScheduler(DropPolicy(), exit_queue_threshold=value)


def test_queue_guard_refuses_missing_total_instead_of_using_eligible_count():
    switch = BurstSwitchScheduler(DropPolicy(), exit_queue_threshold=8)
    with pytest.raises(ValueError, match="total_waiting_count"):
        switch.decide(replace(snapshot(0), total_waiting_count=None))


def test_total_waiting_includes_deferred_requests_but_not_future_arrivals():
    from llm_triage.simulation import Decision
    kernel = TriageKernel(defer_retry_s=.25)
    first = kernel.reset([Request("a", 0, 16, 2, 5), Request("b", 0, 16, 2, 5),
                          Request("future", 100, 16, 2, 105)])
    assert first.queue_length == first.total_waiting_count == 2
    kernel.apply(Decision("a", Action.DEFER))
    second = kernel.snapshot()
    assert second.queue_length == 1
    assert second.total_waiting_count == 2
    assert [v.request_id for v in second.queue_requests] == ["b"]


def test_evaluation_includes_fixed_and_switching_dqn_with_paired_cohorts():
    from experiments.train_dqn import evaluate
    from llm_triage.rl.dqn import DQN
    from llm_triage.workload.transforms import ReplayWindow

    replay = ReplayWindow(tuple(Request(str(i), time, 16, 2, time + 5)
                                for i, time in enumerate([0, 11, 11, 11, 14])), 20, 0, 1)
    model = DQN()
    before = model.copy_weights()
    rows = evaluate({"dqn": model}, [(0, None, replay)], HardwareConfig(), ServiceProfile(),
                    2, dict(max_defers=5, defer_retry_s=0.25), baselines=True,
                    burst_switch_config=BurstSwitchConfig())
    assert {r["policy"] for r in rows} == {"fcfs", "length_aware", "static_slo_aware", "dqn", "switch_dqn"}
    assert {r["arrivals"] for r in rows} == {5}
    hybrid = next(r for r in rows if r["policy"] == "switch_dqn")
    assert hybrid["switch_count"] >= 1
    assert hybrid["custom_decisions"] > 0
    assert json.loads(hybrid["switch_trace_json"])[0]["mode"] == "custom"
    assert all((before[key] == model.params[key]).all() for key in before)


@pytest.mark.parametrize("keyword", ["candidate_order", "candidate_selector"])
@pytest.mark.parametrize("order, attainment", [("length_aware", 1.0), ("fcfs", .5)])
def test_custom_mode_keeps_the_same_order_as_fixed_dqn_for_both_argument_names(keyword, order, attainment):
    from experiments.train_dqn import evaluate
    from llm_triage.workload.transforms import ReplayWindow

    class Admit:
        def act(self, observation, mask):
            return 0

    replay = ReplayWindow((Request("long", 1, 1000, 1, 6), Request("short", 1, 1, 1, 1.1)), 10, 0, 1)
    config = BurstSwitchConfig(recent_window_s=.01, reference_window_s=.01,
                               min_recent_arrivals=1, min_reference_rps=.01, min_dwell_s=0)
    profile = ServiceProfile(prefill_overhead_s=.01, prefill_rate=1000, prefill_quadratic_s=0)
    rows = evaluate({"dqn": Admit()}, [(0, None, replay)], HardwareConfig(max_batch_size=1), profile,
                    1, dict(max_defers=5, defer_retry_s=.25), burst_switch_config=config, **{keyword: order})
    assert all(row["slo_attainment"] == attainment for row in rows)
    hybrid = next(row for row in rows if row["policy"] == "switch_dqn")
    assert hybrid["custom_decisions"] > 0


def test_burst_switch_forwards_output_length_ranker_to_rl_only():
    from llm_triage.rl import RLPolicyCallback, scores_to_normalized_ranks
    from llm_triage.scheduling.policy_selector import SELECTOR_FEATURES, LearnedSwitchScheduler

    seen_obs = []

    class RecordingAdmit:
        def act(self, obs, mask):
            seen_obs.append(float(obs[-1]))
            return 0

    class StubPromptRanker:
        def __init__(self):
            self.calls = 0
            self.scored_ids = []

        def score_requests(self, requests):
            self.calls += 1
            self.scored_ids.extend(r.request_id for r in requests)
            # Shorter prompt text -> higher score -> rank 0.0 (shortest expected output)
            return {r.request_id: -float(len(r.prompt or "")) for r in requests}

        def rank_requests(self, requests):
            return scores_to_normalized_ranks(
                self.score_requests(requests),
                higher_means_shorter=True,
            )

    ranker = StubPromptRanker()
    rl_cb = RLPolicyCallback(RecordingAdmit(), output_length_ranker=ranker)
    cfg = BurstSwitchConfig(
        recent_window_s=1.0, reference_window_s=2.0,
        enter_ratio=2.0, exit_ratio=1.2,
        min_reference_rps=1.0, min_recent_arrivals=2, min_dwell_s=0.0,
    )
    switch = BurstSwitchScheduler(rl_cb, cfg)
    assert switch.rank_by_output_length is True
    assert switch.lazy_output_length_ranking is True
    assert switch.output_length_ranker is ranker

    # Two calm concurrent arrivals at t=0.0 (FCFS mode: "calm_long" arrives before "calm_short"),
    # then a burst of three concurrent arrivals at t=4.0 (RL custom mode: ranked by prompt ranker).
    requests = [
        Request("calm_long", 0.0, 16, 2, 10.0, prompt="x" * 200),
        Request("calm_short", 0.0, 16, 2, 10.0, prompt="x" * 10),
        Request("burst_long", 4.0, 16, 2, 14.0, prompt="x" * 300),
        Request("burst_short", 4.0, 16, 2, 14.0, prompt="x" * 5),
        Request("burst_mid", 4.0, 16, 2, 14.0, prompt="x" * 100),
    ]
    profile = ServiceProfile(prefill_overhead_s=0.01, prefill_quadratic_s=0.0,
                             decode_rate=1000.0, decode_context_s=0.0)
    res = simulate(requests, switch, HardwareConfig(max_batch_size=8), profile)
    decisions = [e.request_id for e in res.events if e.event_type.value == "decision"]

    # Calm arrivals use strict FCFS order and NEVER invoke the ranker
    assert decisions[:2] == ["calm_long", "calm_short"]
    assert "calm_long" not in ranker.scored_ids
    assert "calm_short" not in ranker.scored_ids
    # Burst arrivals switch to custom RL path, invoke ranker ONCE for the 3 burst requests,
    # and order by ranker (shortest -> mid -> longest)
    assert ranker.calls == 1
    assert set(ranker.scored_ids) == {"burst_long", "burst_short", "burst_mid"}
    assert decisions[2:] == ["burst_short", "burst_mid", "burst_long"]
    # RL observation feature[-1] receives real ranks (0.0, 0.5, 1.0)
    assert seen_obs == pytest.approx([0.0, 0.5, 1.0])

    # LearnedSwitchScheduler staying in FCFS mode incurs ZERO ranker calls across the entire episode
    ranker_fcfs = StubPromptRanker()
    rl_cb_fcfs = RLPolicyCallback(RecordingAdmit(), output_length_ranker=ranker_fcfs)
    tree = dict(schema_version=1, features=list(SELECTOR_FEATURES), root=dict(probability=0.0))
    learned = LearnedSwitchScheduler(rl_cb_fcfs, tree, config=cfg)
    assert learned.rank_by_output_length is True
    assert learned.lazy_output_length_ranking is True
    assert learned.output_length_ranker is ranker_fcfs
    res_learned = simulate(requests, learned, HardwareConfig(max_batch_size=8), profile)
    assert ranker_fcfs.calls == 0
    assert ranker_fcfs.scored_ids == []
    assert [e.request_id for e in res_learned.events if e.event_type.value == "decision"][:2] == [
        "calm_long", "calm_short"
    ]

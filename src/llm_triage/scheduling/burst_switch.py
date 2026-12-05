"""Causal FCFS/custom switching using recent versus preceding arrival rates."""

from collections import deque
from dataclasses import dataclass, replace
import math

from llm_triage.simulation import Decision
from .fcfs import FCFSScheduler


@dataclass(frozen=True)
class BurstSwitchConfig:
    recent_window_s: float = 1.0
    reference_window_s: float = 10.0
    enter_ratio: float = 2.0
    exit_ratio: float = 1.2
    min_reference_rps: float = 1.0
    min_recent_arrivals: int = 3
    min_dwell_s: float = 2.0

    def __post_init__(self):
        for name in ("recent_window_s", "reference_window_s", "enter_ratio",
                     "exit_ratio", "min_reference_rps"):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not 1 <= self.exit_ratio < self.enter_ratio:
            raise ValueError("Require 1 <= exit_ratio < enter_ratio")
        if isinstance(self.min_dwell_s, bool) or not math.isfinite(self.min_dwell_s) or self.min_dwell_s < 0:
            raise ValueError("min_dwell_s must be finite and nonnegative")
        if type(self.min_recent_arrivals) is not int or self.min_recent_arrivals < 1:
            raise ValueError("min_recent_arrivals must be a positive integer")


class BurstSwitchScheduler:
    """Use FCFS in calm traffic and a frozen custom callback during bursts.

    Arrival notifications come from the kernel, including arrivals when no
    admission decision is possible. No lengths, future arrivals, or outcomes
    enter the detector. Switches take effect only at scheduling decisions.
    """

    def __init__(self, custom, config=None, *, exit_queue_threshold=None):
        if exit_queue_threshold is not None and (
                type(exit_queue_threshold) is not int or exit_queue_threshold < 1):
            # The current candidate is included, so zero could never permit
            # recovery at an actual scheduling decision.
            raise ValueError("exit_queue_threshold must be a positive integer or None")
        self.custom = custom
        self.config = config or BurstSwitchConfig()
        self.exit_queue_threshold = exit_queue_threshold
        self.fcfs = FCFSScheduler()
        self._rank_resolver = None
        self.reset_episode()

    @property
    def rank_by_output_length(self) -> bool:
        return bool(getattr(self.custom, "rank_by_output_length", False))

    @property
    def output_length_ranker(self):
        return getattr(self.custom, "output_length_ranker", None)

    @property
    def lazy_output_length_ranking(self) -> bool:
        return self.rank_by_output_length

    def bind_rank_resolver(self, resolver):
        self._rank_resolver = resolver

    def _dispatch_active_policy(self, state):
        self.decisions[self.mode] += 1
        if self.mode == "custom":
            policy = self.custom
            if self._rank_resolver is not None and state.queue_requests:
                ranks = self._rank_resolver([r.request_id for r in state.queue_requests])
                ranked_queue = tuple(
                    replace(r, output_length_rank=float(ranks.get(r.request_id, r.output_length_rank)))
                    for r in state.queue_requests
                )
                state = replace(state, queue_requests=ranked_queue)
            priority = getattr(policy, "priority", None)
            candidate = min(state.queue_requests, key=priority) if priority else state.queue_requests[0]
        else:
            policy = self.fcfs
            candidate = state.queue_requests[0]
        selected = replace(state, candidate=candidate)
        action = policy.decide(selected)
        return action if hasattr(action, "request_id") else Decision(candidate.request_id, action)

    def reset_episode(self):
        self.arrivals = deque()
        self.mode = "fcfs"
        self.last_switch_s = 0.0
        self.last_arrival_s = -math.inf
        self.switches = []
        self.decisions = {"fcfs": 0, "custom": 0}
        self.queue_guard_holds = 0

    def _prune(self, now):
        cutoff = now - self.config.recent_window_s - self.config.reference_window_s
        while self.arrivals and self.arrivals[0] <= cutoff:
            self.arrivals.popleft()

    def observe_arrival(self, timestamp_s):
        if not math.isfinite(timestamp_s) or timestamp_s < 0 or timestamp_s < self.last_arrival_s:
            raise ValueError("Arrival times must be finite, nonnegative and chronological")
        self.last_arrival_s = timestamp_s
        self._prune(timestamp_s)
        self.arrivals.append(timestamp_s)

    def decide(self, state):
        now = state.now_s
        if self.last_arrival_s > now:
            raise ValueError("Detector received a future arrival")
        cfg = self.config
        backlog = None
        if self.exit_queue_threshold is not None:
            backlog = getattr(state, "total_waiting_count", None)
            if type(backlog) is not int or backlog < len(state.queue_requests):
                raise ValueError("Queue recovery guard requires a valid total_waiting_count")
        self._prune(now)
        recent = sum(time > now - cfg.recent_window_s for time in self.arrivals)
        reference = len(self.arrivals) - recent
        recent_rps = recent / cfg.recent_window_s
        reference_rps = reference / cfg.reference_window_s
        ratio = recent_rps / max(cfg.min_reference_rps, reference_rps)
        ready = now >= cfg.recent_window_s + cfg.reference_window_s
        if ready and now - self.last_switch_s >= cfg.min_dwell_s:
            next_mode = self.mode
            if self.mode == "fcfs" and recent >= cfg.min_recent_arrivals and ratio >= cfg.enter_ratio:
                next_mode = "custom"
            elif self.mode == "custom" and ratio <= cfg.exit_ratio:
                if self.exit_queue_threshold is None or backlog <= self.exit_queue_threshold:
                    next_mode = "fcfs"
                else:
                    self.queue_guard_holds += 1
            if next_mode != self.mode:
                self.switches.append(dict(time_s=now, previous=self.mode, mode=next_mode,
                                          recent_rps=recent_rps, reference_rps=reference_rps, ratio=ratio))
                if self.exit_queue_threshold is not None:
                    self.switches[-1].update(total_waiting_count=backlog,
                                             exit_queue_threshold=self.exit_queue_threshold)
                self.mode = next_mode
                self.last_switch_s = now
        return self._dispatch_active_policy(state)

"""Shared wall-clock admission MDP for experiments and the live demo.

No simulator timings, KV estimates, or output truth in observations.

The serving harness alone sees requested output lengths, to replay trace lengths.
The actor receives only FEATURES and feasibility masks. Rewards from completions
are collected between consecutive decisions, including the final drain.
"""
import asyncio
from collections import deque
import json
import math
import time

import numpy as np

FEATURES = (
    'candidate_slack_ratio', 'candidate_wait_ratio', 'input_tokens_log',
    'queue_length_log', 'queue_min_slack_ratio', 'queue_mean_slack_ratio',
    'client_inflight_fraction', 'recent_rps_scaled', 'reference_rps_scaled',
    'burst_ratio_scaled', 'candidate_defers_fraction', 'remaining_drop_allowance',
    'observed_completion_latency_ratio', 'observed_error_fraction', 'episode_progress',
)
ADMIT, DEFER, DROP = range(3)


def drop_allowed(arrivals, drops):
    return (drops + 1) * 20 <= arrivals


class RealAdmission:
    def __init__(self, session, base_url, model, *, max_inflight=32,
                 slo_s=5., retry_s=.25, max_defers=20, timeout_s=180., token_id=1000):
        self.session, self.base_url, self.model = session, base_url, model
        self.capacity, self.slo = max_inflight, slo_s
        self.retry, self.max_defers, self.timeout = retry_s, max_defers, timeout_s
        self.token_id = token_id
        if min(max_inflight, slo_s, retry_s, max_defers, timeout_s) <= 0:
            raise ValueError('Require positive serving and decision limits')

    async def complete(self, row, origin):
        sent = time.perf_counter() - origin
        first, usage, error = None, None, None
        try:
            async with asyncio.timeout(self.timeout):
                async with self.session.post(self.base_url + '/v1/completions', json={
                    'model': self.model, 'prompt': [self.token_id] * row['input_tokens'],
                    'temperature': 0, 'max_tokens': row['output_tokens'], 'ignore_eos': True,
                    'stream': True, 'stream_options': {'include_usage': True},
                    'skip_special_tokens': False,
                }) as response:
                    response.raise_for_status()
                    async for raw in response.content:
                        line = raw.decode().strip()
                        if not line.startswith('data: ') or line == 'data: [DONE]':
                            continue
                        item = json.loads(line[6:])
                        if item.get('usage'):
                            usage = item['usage']
                        if first is None and any(c.get('text') for c in item.get('choices', [])):
                            first = time.perf_counter() - origin
                    if (first is None or usage is None or
                            usage.get('completion_tokens') != row['output_tokens'] or
                            usage.get('prompt_tokens') != row['input_tokens']):
                        raise RuntimeError('Token counts or generated text do not match the trace')
        except Exception as exc:
            error = f'{type(exc).__name__}: {exc}'
        now = time.perf_counter() - origin
        return dict(request_id=row['request_id'], arrival_s=row['arrival_s'], sent_s=sent,
                    completion_s=now, latency_s=now-row['arrival_s'],
                    ttft_s=None if first is None else first-row['arrival_s'],
                    usage=usage, error=error, dropped=False,
                    on_time=error is None and now-row['arrival_s'] <= self.slo)

    def features(self, candidate, queue, active, recent, now, horizon, arrivals, drops,
                 latency_ema, completed, errors):
        # The queued dictionaries include server-only lengths. Never expose them to actors.
        slack = [(self.slo-(now-r['arrival_s']))/self.slo for r in queue]
        current = sum(t > now-2 for t in recent)/2
        reference = sum(now-12 < t <= now-2 for t in recent)/10
        values = [
            (self.slo-(now-candidate['arrival_s']))/self.slo,
            (now-candidate['arrival_s'])/self.slo,
            math.log1p(candidate['input_tokens'])/10,
            math.log1p(len(queue))/5, min(slack), sum(slack)/len(slack),
            len(active)/self.capacity, current/100, reference/100,
            current/max(reference, .5)/10, candidate['defers']/self.max_defers,
            (arrivals//20-drops)/max(1, arrivals//20), latency_ema/self.slo,
            errors/max(1, completed), now/max(horizon, .001),
        ]
        return np.clip(np.asarray(values, dtype=np.float32), -10, 10)

    async def run(self, workload, actor, *, observe=None, progress=None, progress_interval_s=.25):
        if progress is not None and progress_interval_s <= 0:
            raise ValueError('Progress interval must be positive')
        rows, horizon = workload['requests'], workload['horizon_s']
        feature_horizon = workload.get('feature_horizon_s', horizon)
        if not math.isfinite(feature_horizon) or feature_horizon <= 0:
            raise ValueError('Feature horizon must be positive and finite')
        if not rows or horizon <= 0:
            raise ValueError('Need a nonempty positive-duration workload')
        if any(a['arrival_s'] > b['arrival_s'] for a,b in zip(rows, rows[1:])):
            raise ValueError('Workload must be chronological')
        if len({r['request_id'] for r in rows}) != len(rows):
            raise ValueError('Duplicate request IDs')
        if any(r['arrival_s'] < 0 or r['arrival_s'] >= horizon or
               r['input_tokens'] < 1 or r['output_tokens'] < 1 for r in rows):
            raise ValueError('Invalid request timing or length')
        origin = time.perf_counter()
        queue, active, results, recent, decisions = [], {}, [], deque(), []
        index = drops = errors = completed = 0
        reward_pending, total_reward, latency_ema = 0., 0., 0.
        previous = None
        admitted = defers = on_time = switches = 0
        last_emit, mode, mode_since = -float('inf'), 0, 0.
        last_action, admit_feasible, decision_ms = None, None, 0.

        def emit(force=False):
            nonlocal last_emit
            if progress is None:
                return
            stamp = time.perf_counter()-origin
            if not force and stamp-last_emit < progress_interval_s:
                return
            last_emit = stamp
            current = sum(t > stamp-2 for t in recent)/2
            reference = sum(stamp-12 < t <= stamp-2 for t in recent)/10
            progress(dict(elapsed_s=stamp, total=len(rows), arrived=index,
                          queued=len(queue), inflight=len(active), admitted=admitted,
                          completed=completed-errors, errors=errors, on_time=on_time,
                          dropped=drops, defer_decisions=defers, mode=mode,
                          mode_since_s=mode_since, switches=switches,
                          recent_rps=current, reference_rps=reference,
                          last_action=last_action, admit_feasible=admit_feasible,
                          last_decision_ms=decision_ms))

        emit(force=True)
        try:
            while index < len(rows) or queue or active:
                now = time.perf_counter()-origin
                while index < len(rows) and rows[index]['arrival_s'] <= now:
                    row = dict(rows[index], ready_s=rows[index]['arrival_s'], defers=0)
                    queue.append(row); recent.append(row['arrival_s']); index += 1
                while recent and recent[0] <= now-12:
                    recent.popleft()
                for task in list(active):
                    if task.done():
                        result = task.result(); del active[task]; results.append(result)
                        completed += 1; errors += int(result['error'] is not None)
                        on_time += int(result['on_time'])
                        latency_ema = (.9*latency_ema + .1*result['latency_s']
                                       if completed > 1 else result['latency_s'])
                        reward_pending += 1. if result['on_time'] else -1.
                eligible = [r for r in queue if r['ready_s'] <= now]
                candidate = next((r for r in eligible if len(active) < self.capacity or
                                  r['defers'] < self.max_defers), None)
                if candidate is not None:
                    mask = np.asarray([len(active) < self.capacity,
                                       candidate['defers'] < self.max_defers,
                                       drop_allowed(index, drops)], dtype=bool)
                    state = self.features(candidate, queue, active, recent, now, feature_horizon,
                                          index, drops, latency_ema, completed, errors)
                    if previous is not None:
                        old_state, old_action, old_now = previous
                        if observe:
                            observe(old_state, old_action, reward_pending, state, False,
                                    actor.learning_mask(mask, now) if hasattr(actor, 'learning_mask') else mask,
                                    now-old_now)
                        total_reward += reward_pending; reward_pending = 0.
                    decision_started = time.perf_counter() if progress is not None else None
                    action, learn_action = actor(state.copy(), mask.copy(), now)
                    changed = False
                    if progress is not None:
                        decision_ms = (time.perf_counter()-decision_started)*1000
                        selected = learn_action if getattr(actor, 'policy', None) in ('burst','learned') else int(getattr(actor, 'policy', None) == 'dqn')
                        changed = selected != mode
                        if changed:
                            mode, mode_since, switches = selected, now, switches+1
                        last_action, admit_feasible = int(action), bool(mask[ADMIT])
                    if action not in (0,1,2) or not mask[action]:
                        raise ValueError(f'Actor chose masked action {action}')
                    previous = (state, learn_action, now)
                    decisions.append(dict(time_s=now, request_id=candidate['request_id'],
                                          action=int(action), learning_action=int(learn_action),
                                          arrivals=index, drops_before=drops))
                    if action == ADMIT:
                        admitted += 1
                        queue.remove(candidate)
                        task = asyncio.create_task(self.complete(candidate, origin))
                        active[task] = candidate
                    elif action == DEFER:
                        defers += 1
                        candidate['defers'] += 1; candidate['ready_s'] = now+self.retry
                        reward_pending -= .02*self.retry
                    else:
                        queue.remove(candidate); drops += 1; reward_pending -= .2
                        results.append(dict(request_id=candidate['request_id'],
                                            arrival_s=candidate['arrival_s'], completion_s=now,
                                            dropped=True, on_time=False, error=None))
                    emit(force=changed)
                    await asyncio.sleep(0)
                    continue
                # Wake for actual completions, arrivals, or a deferred request becoming eligible.
                wake = [rows[index]['arrival_s']] if index < len(rows) else []
                wake += [r['ready_s'] for r in queue if r['ready_s'] > now]
                timeout = max(.001, min(wake)-now) if wake else .1
                emit()
                if progress is not None:
                    timeout = min(timeout, progress_interval_s)
                if active:
                    await asyncio.wait(active, timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
                else:
                    await asyncio.sleep(timeout)
            # Preserve trailing quiet time, so paired episodes have the same arrival horizon.
            if progress is None:
                await asyncio.sleep(max(0, horizon-(time.perf_counter()-origin)))
            else:
                while time.perf_counter()-origin < horizon:
                    emit()
                    await asyncio.sleep(min(progress_interval_s, max(0, horizon-(time.perf_counter()-origin))))
                emit(force=True)
            if previous is not None:
                state, action, stamp = previous
                if observe:
                    observe(state, action, reward_pending, np.zeros(len(FEATURES)), True,
                            np.ones(3, dtype=bool), time.perf_counter()-origin-stamp)
                total_reward += reward_pending
        finally:
            for task in active:
                task.cancel()
            if active:
                await asyncio.gather(*active, return_exceptions=True)
        if len(results) != len(rows) or len({r['request_id'] for r in results}) != len(rows):
            raise RuntimeError('Incomplete episode accounting')
        good = [r for r in results if not r['dropped'] and r['error'] is None]
        def percentile(key, p):
            values = sorted(r[key] for r in good if r[key] is not None)
            return values[max(0, math.ceil(len(values)*p)-1)] if values else None
        return dict(arrivals=len(rows), completed=len(good), errors=errors, drops=drops,
                    on_time=sum(r['on_time'] for r in results),
                    attainment=sum(r['on_time'] for r in results)/len(rows),
                    goodput_rps=sum(r['on_time'] for r in results)/horizon,
                    p95_latency_s=percentile('latency_s', .95),
                    p95_ttft_s=percentile('ttft_s', .95), reward=total_reward,
                    elapsed_s=time.perf_counter()-origin, rows=results, decisions=decisions)


def fcfs_action(mask):
    # Waiting for capacity is an explicit defer; it never consumes drop allowance.
    return ADMIT if mask[ADMIT] else DEFER


class Actor:
    def __init__(self, policy, model=None, *, epsilon=0., selector=None):
        self.policy, self.model, self.selector, self.epsilon = policy, model, selector, epsilon
        self.mode, self.last_switch = 0, -float('inf')
        self.mode_counts = [0, 0]

    def learning_mask(self, admission_mask, now):
        if self.policy != 'learned':
            return admission_mask
        mask = np.array([True, True, False])
        if now-self.last_switch < 2:
            mask[:] = False; mask[self.mode] = True
        return mask

    def __call__(self, state, mask, now):
        if self.policy == 'fcfs':
            action = fcfs_action(mask)
            return action, action
        if self.policy == 'dqn':
            action = self.model.act(state, mask, epsilon=self.epsilon)
            return action, action
        if self.policy == 'burst':
            if now-self.last_switch >= 2:
                ratio = state[9]*10
                mode = 1 if ratio >= 1.8 else 0 if ratio <= 1.2 else self.mode
                if mode != self.mode:
                    self.mode, self.last_switch = mode, now
        elif self.policy == 'learned':
            # A second Double-DQN selects FCFS or frozen DQN. Both share one queue
            # and one prefix drop allowance. Its two-action schema is recorded.
            mode_mask = self.learning_mask(mask, now)
            mode = self.selector.act(state, mode_mask, epsilon=self.epsilon)
            if mode != self.mode:
                self.mode, self.last_switch = mode, now
        else:
            raise ValueError('Unknown policy')
        self.mode_counts[self.mode] += 1
        action = (self.model.act(state, mask) if self.mode else fcfs_action(mask))
        return action, self.mode

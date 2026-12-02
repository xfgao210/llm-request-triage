import asyncio
import json

import numpy as np
import pytest
from aiohttp import web, ClientSession

from experiments.real_admission import RealAdmission, Actor, FEATURES, drop_allowed
from llm_triage.rl.dqn import DQN
from llm_triage.rl.environment import ACTIONS


async def exercise(actor, *, n=24, fail=False, capacity=2, observe=None):
    async def completion(req):
        body = await req.json()
        if fail:
            return web.Response(status=503)
        await asyncio.sleep(.006)
        events = [dict(choices=[dict(text='test')]), dict(choices=[], usage=dict(
            prompt_tokens=len(body['prompt']), completion_tokens=body['max_tokens']))]
        return web.Response(text=''.join('data: '+json.dumps(e)+'\n\n' for e in events)
                            +'data: [DONE]\n\n', content_type='text/event-stream')
    app = web.Application(); app.router.add_post('/v1/completions', completion)
    runner = web.AppRunner(app); await runner.setup()
    site = web.TCPSite(runner, '127.0.0.1', 0); await site.start()
    port = site._server.sockets[0].getsockname()[1]
    workload = dict(horizon_s=.03, requests=[dict(request_id=str(i), arrival_s=0.,
                                               input_tokens=5, output_tokens=3) for i in range(n)])
    try:
        async with ClientSession() as session:
            env = RealAdmission(session, f'http://127.0.0.1:{port}', 'test',
                                max_inflight=capacity, slo_s=.05, retry_s=.002, max_defers=2)
            return await env.run(workload, actor, observe=observe)
    finally:
        await runner.cleanup()


def test_real_completions_and_final_drain_rewards_are_not_lost():
    transitions = []
    result = asyncio.run(exercise(Actor('fcfs'), observe=lambda *a: transitions.append(a)))
    assert result['completed'] == 24 and result['errors'] == result['drops'] == 0
    assert len(result['rows']) == 24
    assert sum(t[2] for t in transitions) == pytest.approx(result['reward'])
    assert sum(t[4] for t in transitions) == 1
    assert transitions[-1][2] != 0
    assert all(t[6] >= 0 for t in transitions)


def test_drop_budget_and_backend_errors_are_accounted():
    def greedy(state, mask, now):
        action = 2 if mask[2] else 0 if mask[0] else 1
        return action, action
    result = asyncio.run(exercise(greedy, n=40))
    assert result['drops'] == 2
    assert all((d['drops_before']+1)*20 <= d['arrivals']
               for d in result['decisions'] if d['action'] == 2)
    failed = asyncio.run(exercise(Actor('fcfs'), n=3, fail=True))
    assert failed['errors'] == 3 and failed['completed'] == failed['on_time'] == 0


def test_observation_excludes_output_truth():
    env = RealAdmission(None, '', 'test')
    row = dict(arrival_s=0, input_tokens=5, output_tokens=1, defers=0)
    a = env.features(row, [row], {}, [0], 1., 2., 1, 0, .2, 1, 0)
    row['output_tokens'] = 99999
    b = env.features(row, [row], {}, [0], 1., 2., 1, 0, .2, 1, 0)
    np.testing.assert_array_equal(a, b)
    assert a.shape == (len(FEATURES),)
    assert not drop_allowed(19, 0) and drop_allowed(20, 0)
    assert not drop_allowed(39, 1)


def test_real_checkpoint_requires_explicit_feature_schema(tmp_path):
    model = DQN(feature_names=FEATURES)
    path = tmp_path/'real.npz'
    model.save(path, dict(features=list(FEATURES), actions=[a.value for a in ACTIONS]))
    with pytest.raises(ValueError, match='schema'):
        DQN.load(path)
    restored, _ = DQN.load(path, feature_names=FEATURES)
    np.testing.assert_array_equal(restored.forward(np.zeros(len(FEATURES))),
                                  model.forward(np.zeros(len(FEATURES))))


def test_selector_learning_masks_use_modes_and_enforce_dwell():
    class Fixed:
        def act(self, state, mask, epsilon=0):
            assert mask[1]
            return 1
    actor = Actor('learned', Fixed(), selector=Fixed())
    actor(np.zeros(len(FEATURES)), np.ones(3, dtype=bool), 0.)
    np.testing.assert_array_equal(actor.learning_mask(np.ones(3), 1.), [False,True,False])
    np.testing.assert_array_equal(actor.learning_mask(np.ones(3), 2.), [True,True,False])

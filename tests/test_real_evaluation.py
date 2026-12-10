import argparse
import asyncio
import datetime as dt
import hashlib
import json

from aiohttp import web
import pytest

from experiments.evaluate_real_backend import Evaluation
from experiments.real_admission import FEATURES
from llm_triage.rl.dqn import DQN
from llm_triage.rl.environment import ACTIONS


def make_inputs(tmp_path):
    plan = tmp_path/'plan.json'
    cases = [dict(split=split, window=0, horizon_s=.01, requests=[dict(
        request_id='0', arrival_s=0., input_tokens=5, output_tokens=2)])
        for split in ('train', 'test')]
    plan.write_text(json.dumps(dict(seeds=[7], cases=cases, slo_s=5., max_inflight=4)))
    digest = hashlib.sha256(plan.read_bytes()).hexdigest()
    for kind in ('dqn', 'selector'):
        DQN(seed=7, feature_names=FEATURES).save(tmp_path/f'{kind}-seed7-best.npz', dict(
            features=list(FEATURES), actions=[a.value for a in ACTIONS],
            kind=kind, seed=7, plan_sha256=digest))
    return argparse.Namespace(plan=plan, checkpoints=tmp_path, output=tmp_path/'output',
        seed=7, deadline=(dt.datetime.now(dt.timezone.utc)+dt.timedelta(hours=1)).isoformat(),
        base_url='', multipliers=[8], smoke_only=False)


def test_frozen_replay_preserves_weights_and_never_learns(tmp_path):
    args = make_inputs(tmp_path)
    before = {p.name:p.read_bytes() for p in tmp_path.glob('*.npz')}

    async def scenario():
        async def completion(req):
            body = await req.json()
            events = [dict(choices=[dict(text='x')]), dict(choices=[], usage=dict(
                prompt_tokens=len(body['prompt']), completion_tokens=body['max_tokens']))]
            return web.Response(text=''.join('data: '+json.dumps(e)+'\n\n' for e in events)
                +'data: [DONE]\n\n', content_type='text/event-stream')
        app = web.Application()
        app.router.add_get('/v1/models', lambda r:web.json_response(dict(
            data=[dict(id='Qwen/Qwen2.5-0.5B-Instruct')])))
        app.router.add_get('/metrics', lambda r:web.Response(text='mock 1\n'))
        app.router.add_post('/v1/completions', completion)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, '127.0.0.1', 0)
        await site.start()
        args.base_url = f'http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}'
        try:
            await Evaluation(args).run()
        finally:
            await runner.cleanup()

    asyncio.run(scenario())
    rows = [json.loads(x) for x in (args.output/'episodes.jsonl').read_text().splitlines()]
    assert len(rows) == 5
    assert {r['policy'] for r in rows if r['stage'] == 'frozen_test'} == {
        'fcfs', 'dqn', 'burst', 'learned'}
    assert all(r['errors'] == 0 and r['learning_updates'] == 0 for r in rows)
    assert json.loads((args.output/'status.json').read_text())['completed']
    assert before == {p.name:p.read_bytes() for p in tmp_path.glob('*.npz')}


def test_reject_changed_plan_before_creating_output(tmp_path):
    args = make_inputs(tmp_path)
    args.plan.write_text(args.plan.read_text()+'\n')
    with pytest.raises(ValueError, match='plan hash mismatch'):
        Evaluation(args)
    assert not args.output.exists()

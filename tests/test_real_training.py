import argparse
import asyncio
import datetime as dt
import json

from aiohttp import web

from experiments.train_real_backend import Training


def test_train_select_freeze_and_paired_test_against_http_backend(tmp_path):
    async def scenario():
        async def completion(req):
            body = await req.json()
            events = [dict(choices=[dict(text='x')]),dict(choices=[],usage=dict(
                prompt_tokens=len(body['prompt']),completion_tokens=body['max_tokens']))]
            return web.Response(text=''.join('data: '+json.dumps(e)+'\n\n' for e in events)
                                +'data: [DONE]\n\n',content_type='text/event-stream')
        app=web.Application()
        app.router.add_get('/v1/models',lambda r:web.json_response(dict(data=[dict(id='test')])))
        app.router.add_get('/metrics',lambda r:web.Response(text='mock_metric 1\n'))
        app.router.add_post('/v1/completions',completion)
        runner=web.AppRunner(app);await runner.setup()
        site=web.TCPSite(runner,'127.0.0.1',0);await site.start()
        port=site._server.sockets[0].getsockname()[1]
        cases=[dict(split=split,window=0,horizon_s=.01,requests=[dict(
            request_id=str(i),arrival_s=0.,input_tokens=5,output_tokens=2)
            for i in range(300 if split=='train' else 5)])
            for split in ['train','validation','test']]
        plan=dict(seeds=[7],cases=cases,train_multipliers=[1,4,8],evaluation_multipliers=[1,8],
                  slo_s=1.,max_inflight=8,retry_s=.001,max_defers=2,
                  dqn_episodes=2,selector_episodes=2)
        path=tmp_path/'plan.json';path.write_text(json.dumps(plan))
        args=argparse.Namespace(plan=path,output=tmp_path/'result',
            deadline=(dt.datetime.now(dt.timezone.utc)+dt.timedelta(hours=1)).isoformat(),
            base_url=f'http://127.0.0.1:{port}')
        try:
            await Training(args).run()
        finally:
            await runner.cleanup()
        return args.output
    output=asyncio.run(scenario())
    status=json.loads((output/'status.json').read_text())
    assert status['completed'] is True
    rows=[json.loads(l) for l in (output/'episodes.jsonl').read_text().splitlines()]
    assert all(r['errors']==0 for r in rows)
    assert any(r['learning_updates']>0 for r in rows if r['stage']=='train_dqn')
    assert (output/'dqn-seed7-best.npz').exists() and (output/'selector-seed7-best.npz').exists()
    tests=[r for r in rows if r['stage']=='frozen_test']
    assert len(tests)==8 and all(r['arrivals']==5 for r in tests)
    assert {r['policy'] for r in tests}=={'fcfs','dqn','burst','learned'}

import asyncio
import hashlib
import json
import pytest
from pathlib import Path

from aiohttp import web, ClientSession

import experiments.live_learned_demo as live
from experiments.real_admission import FEATURES
from llm_triage.rl.dqn import DQN
from llm_triage.rl.environment import ACTIONS


def test_remote_controls_require_key_and_exact_origin(tmp_path,monkeypatch):
    monkeypatch.delenv('TRIAGE_API_KEY',raising=False)
    artifacts=tmp_path/'artifacts';inputs(artifacts)
    origin='https://hennyi-yin.github.io';token='test-only-key-'+'x'*40
    with pytest.raises(ValueError,match='at least 32'):
        live.create_app(artifacts=artifacts,allowed_origin=origin,control_token='short')
    async def run():
        app=live.create_app('http://127.0.0.1:1',artifacts,tmp_path/'runs',allowed_origin=origin,control_token=token)
        runner,url=await serve(app)
        try:
            async with ClientSession() as client:
                preflight=await client.options(url+'/api/run',headers={'Origin':origin,'Access-Control-Request-Headers':'authorization,content-type'})
                assert preflight.status==204 and preflight.headers['Access-Control-Allow-Origin']==origin
                for route in ('health','events','snapshots','run','stop'):
                    method=client.post if route in ('run','stop') else client.get
                    response=await method(url+'/api/'+route,headers={'Origin':origin})
                    assert response.status==401 and response.headers['Access-Control-Allow-Origin']==origin
                headers={'Origin':origin,'Authorization':'Bearer '+token}
                response=await client.get(url+'/api/health',headers=headers)
                assert response.status==200 and response.headers['Access-Control-Allow-Origin']==origin
                assert token not in await response.text()
                response=await client.get(url+'/api/snapshots?since=-1',headers=headers)
                assert response.status==200 and (await response.json())['events'][0]['run']['phase']=='idle'
                async with client.get(url+'/api/events',headers=headers) as events:
                    assert events.status==200 and events.headers['Access-Control-Allow-Origin']==origin
                    assert (await events.content.readline()).startswith(b'data: ')
                headers['Origin']='https://wrong.example'
                assert (await client.get(url+'/api/health',headers=headers)).status==403
                assert app[live.DEMO_KEY].task is None
        finally:await runner.cleanup()
    asyncio.run(run())


def inputs(path):
    path.mkdir()
    plan = dict(seeds=[27],cases=[dict(split='test',requests=[dict(
        request_id=str(i),arrival_s=i*.01,input_tokens=3,output_tokens=2) for i in range(20)])])
    (path/'plan.json').write_text(json.dumps(plan))
    digest = hashlib.sha256((path/'plan.json').read_bytes()).hexdigest()
    for kind in ('dqn','selector'):
        model = DQN(seed=27,feature_names=FEATURES)
        for value in model.params.values():
            value.fill(0)
        model.params['b2'][0 if kind=='dqn' else 1] = 1
        model.save(path/f'{kind}-seed27-best.npz',dict(kind=kind,seed=27,
            features=list(FEATURES),actions=[a.value for a in ACTIONS],plan_sha256=digest))


async def serve(app):
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner,'127.0.0.1',0)
    await site.start()
    return runner,f'http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}'


def test_real_http_controls_sse_and_frozen_checkpoint_roundtrip(tmp_path,monkeypatch):
    monkeypatch.delenv('TRIAGE_API_KEY',raising=False)
    artifacts=tmp_path/'artifacts';inputs(artifacts)
    original=live.workload
    def tiny(plan,count,pattern):
        result=original(plan,count,pattern)
        result['horizon_s']=.06
        for i,row in enumerate(result['requests']):row['arrival_s']=i*.0005
        return result
    monkeypatch.setattr(live,'workload',tiny)
    async def run():
        calls=[]
        async def models(request):return web.json_response(dict(data=[dict(id=live.MODEL)]))
        async def completion(request):
            body=await request.json();calls.append(body)
            await asyncio.sleep(.005)
            frames=[dict(choices=[dict(text='test')]),dict(choices=[],usage=dict(
                prompt_tokens=len(body['prompt']),completion_tokens=body['max_tokens']))]
            return web.Response(text=''.join('data: '+json.dumps(v)+'\n\n' for v in frames)+'data: [DONE]\n\n',content_type='text/event-stream')
        mock=web.Application();mock.router.add_get('/v1/models',models);mock.router.add_post('/v1/completions',completion)
        backend,url=await serve(mock)
        app=live.create_app(url,artifacts,tmp_path/'runs',max_seconds=2)
        server,front=await serve(app)
        before={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in artifacts.glob('*.npz')}
        try:
            async with ClientSession() as client:
                health=await (await client.get(front+'/api/health')).json()
                assert health['backend']['ready']
                async with client.get(front+'/api/events') as events:
                    response=await client.post(front+'/api/run',json=dict(seed=27,requests=20,pattern='pulse'))
                    assert response.status==202
                    observed=[]
                    async with asyncio.timeout(3):
                        async for line in events.content:
                            if not line.startswith(b'data: '):continue
                            value=json.loads(line[6:]);observed.append(value)
                            if value['run']['phase'] in ('complete','failed'):break
                    final=observed[-1]['run']
                    assert final['phase']=='complete'
                    assert final['arrived']==final['admitted']==final['completed']==final['on_time']==20
                    assert final['errors']==final['dropped']==final['queued']==final['inflight']==0
                    assert final['mode']==1 and final['switches']==1
                    assert len(calls)==20 and all(c['stream'] and c['ignore_eos'] for c in calls)
                    assert any(v['run']['mode']==1 and v['run']['phase']=='running' for v in observed)
                    assert all(v['run']['inflight']<=32 for v in observed)
                    batch=await (await client.get(front+'/api/snapshots?since=-1')).json()
                    assert batch['events'][-1]['run']['phase']=='complete'
                    assert any(v['run']['mode']==1 for v in batch['events'])
                    assert (await client.get(front+'/../pyproject.toml')).status==404
                    assert (await client.get(front+'/live.html')).status==200
            assert before=={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in artifacts.glob('*.npz')}
            result=json.loads(next((tmp_path/'runs').glob('*/result.json')).read_text())
            assert result['learning_updates']==0 and len(result['rows'])==20
        finally:
            await server.cleanup();await backend.cleanup()
    asyncio.run(run())


def test_disconnected_backend_rejects_launch_and_cross_origin_controls(tmp_path,monkeypatch):
    monkeypatch.delenv('TRIAGE_API_KEY',raising=False)
    artifacts=tmp_path/'artifacts';inputs(artifacts)
    async def run():
        app=live.create_app('http://127.0.0.1:1',artifacts,tmp_path/'runs')
        runner,url=await serve(app)
        try:
            async with ClientSession() as client:
                assert not (await (await client.get(url+'/api/health')).json())['backend']['ready']
                assert (await client.post(url+'/api/run',json=dict(seed=27,requests=20))).status==503
                assert (await client.post(url+'/api/run',json=dict(seed=27,requests=2001))).status==400
                assert (await client.post(url+'/api/run',json={},headers={'Origin':'https://other.example'})).status==403
            assert app[live.DEMO_KEY].task is None and not (tmp_path/'runs').exists()
        finally:await runner.cleanup()
    asyncio.run(run())


def test_busy_run_cannot_overlap_and_stop_cancels_client_tasks(tmp_path,monkeypatch):
    monkeypatch.delenv('TRIAGE_API_KEY',raising=False)
    artifacts=tmp_path/'artifacts';inputs(artifacts)
    async def run():
        async def models(request):return web.json_response(dict(data=[dict(id=live.MODEL)]))
        async def pending(request):
            await asyncio.sleep(.5)
            return web.Response(text='data: [DONE]\n\n',content_type='text/event-stream')
        mock=web.Application();mock.router.add_get('/v1/models',models)
        mock.router.add_post('/v1/completions',pending)
        backend,url=await serve(mock)
        app=live.create_app(url,artifacts,tmp_path/'runs')
        server,front=await serve(app)
        try:
            async with ClientSession() as client:
                assert (await client.post(front+'/api/run',json=dict(seed=27,requests=20))).status==202
                assert (await client.post(front+'/api/run',json=dict(seed=27,requests=20))).status==409
                stopped=await (await client.post(front+'/api/stop')).json()
                assert stopped['phase']=='cancelled' and stopped['inflight']==0
                assert app[live.DEMO_KEY].task.done()
        finally:await server.cleanup();await backend.cleanup()
    asyncio.run(run())


def test_preview_cancels_unfinished_requests_without_final_metrics(tmp_path,monkeypatch):
    monkeypatch.delenv('TRIAGE_API_KEY',raising=False)
    monkeypatch.setattr(live,'PREVIEW_SECONDS',.1)
    artifacts=tmp_path/'artifacts';inputs(artifacts)
    original=live.workload
    def immediate(plan,count,pattern):
        case=original(plan,count,pattern)
        for row in case['requests']:row['arrival_s']=0
        return case
    monkeypatch.setattr(live,'workload',immediate)
    async def run():
        async def models(request):return web.json_response(dict(data=[dict(id=live.MODEL)]))
        async def pending(request):
            await asyncio.sleep(.4)
            return web.Response(text='data: [DONE]\n\n',content_type='text/event-stream')
        mock=web.Application();mock.router.add_get('/v1/models',models);mock.router.add_post('/v1/completions',pending)
        backend,url=await serve(mock)
        app=live.create_app(url,artifacts,tmp_path/'runs',max_seconds=2)
        server,front=await serve(app)
        try:
            async with ClientSession() as client:
                response=await client.post(front+'/api/run',json=dict(seed=27,requests=20,run_mode='preview'))
                assert response.status==202
                await asyncio.wait_for(app[live.DEMO_KEY].task,1)
                final=app[live.DEMO_KEY].state
                assert final['phase']=='preview_complete'
                assert final['arrived']==final['cancelled_unfinished']==final['inflight_at_cutoff']==20
                assert final['queued']==final['inflight']==final['completed']==final['dropped']==final['errors']==0
                assert 'final_attainment' not in final
                assert final['elapsed_s']>=.1
                assert not list((tmp_path/'runs').glob('*/result.json'))
                telemetry=[json.loads(s) for s in next((tmp_path/'runs').glob('*/telemetry.jsonl')).read_text().splitlines()]
                assert telemetry[-1]['inflight']==20
                assert (await client.post(front+'/api/run',json=dict(seed=27,requests=20,run_mode='invalid'))).status==400
        finally:await server.cleanup();await backend.cleanup()
    asyncio.run(run())

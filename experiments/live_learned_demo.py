"""Loopback-only learned-switch demo that sends real HTTP inference requests.

No model training, cloud provisioning, historical trace playback, or forced mode
changes. Browser controls start a bounded, newly generated pulse workload.
"""
import argparse
from collections import deque
import asyncio
import datetime as dt
import hashlib
import json
import os
import secrets
from pathlib import Path
import uuid
from urllib.parse import urlsplit

import aiohttp
from aiohttp import web

from llm_triage.backends.admission import Actor, FEATURES, RealAdmission
from llm_triage.rl.dqn import DQN

ROOT = Path(__file__).resolve().parents[1]
MODEL = 'Qwen/Qwen2.5-0.5B-Instruct'
SEEDS = (7, 17, 27, 37, 47, 57)
AB_PAUSE_S = 5


def workload(plan, count, pattern):
    """A demonstration workload, explicitly separate from the frozen study."""
    test = next(c for c in plan['cases'] if c['split'] == 'test')
    if pattern == 'trace20':
        full = workload(plan, count, 'trace8')
        return dict(full, pattern=pattern, horizon_s=20., feature_horizon_s=full['horizon_s'],
                    requests=[r for r in full['requests'] if r['arrival_s'] < 20])
    if pattern == 'trace8':
        return dict(test, pattern=pattern, multiplier=8,
                    horizon_s=test['horizon_s']/8,
                    requests=[dict(r, arrival_s=r['arrival_s']/8) for r in test['requests']])
    source = test['requests']
    warm, burst = count//10, count*8//10
    rows = []
    for i in range(count):
        if pattern == 'steady':
            arrival = 30*i/count
        elif i < warm:
            arrival = 10*i/warm
        elif i < warm+burst:
            arrival = 10+10*(i-warm)/burst
        else:
            arrival = 20+10*(i-warm-burst)/(count-warm-burst)
        original = source[i % len(source)]
        rows.append(dict(request_id=f'live-{i}', arrival_s=arrival,
                         input_tokens=original['input_tokens'], output_tokens=original['output_tokens']))
    return dict(requests=rows, horizon_s=30., multiplier=None, pattern=pattern)


class Demo:
    def __init__(self, base_url, artifacts, output, max_seconds=180, api_key=None):
        parts = urlsplit(base_url)
        if parts.scheme not in ('http','https') or not parts.hostname or parts.username or parts.password or parts.query or parts.fragment:
            raise ValueError('Use a server URL without credentials or query parameters; pass keys via TRIAGE_API_KEY')
        self.url = base_url.rstrip('/').removesuffix('/v1')
        self.artifacts, self.output = Path(artifacts), Path(output)
        self.plan_path = self.artifacts/'plan.json'
        self.plan = json.loads(self.plan_path.read_text(encoding='utf8'))
        self.plan_hash = hashlib.sha256(self.plan_path.read_bytes()).hexdigest()
        self.max_seconds, self.api_key = max_seconds, api_key
        self.session = self.task = None
        self.completed_runs = []
        for path in sorted(self.output.glob('*/status.json')):
            saved = json.loads(path.read_text(encoding='utf8'))
            if saved.get('phase') == 'complete' and 'final_attainment' in saved:
                self.completed_runs.append(dict(
                    **{k: saved.get(k) for k in ('id','policy','seed','pattern','requests','on_time','dropped','errors','p95_latency_s','elapsed_s','switches','ab_id')},
                    attainment=saved['final_attainment']))
        self.lock = asyncio.Lock()
        self.listeners = set()
        self.streams = set()
        self.seq = 0
        self.recent_events = deque(maxlen=2048)
        self.state = dict(phase='idle', policy='learned', elapsed_s=0, total=0, arrived=0,
                          queued=0, inflight=0, admitted=0, completed=0, on_time=0,
                          dropped=0, defer_decisions=0, errors=0, mode=0, switches=0)
        self.backend = dict(ready=False, model=None, message='Backend has not been checked')

    def publish(self, **values):
        self.state = dict(self.state, **values)
        self.seq += 1
        event = dict(seq=self.seq, run=self.state, backend=self.backend)
        self.recent_events.append(event)
        for queue in self.listeners:
            if queue.full():
                queue.get_nowait()
            queue.put_nowait(event)

    async def probe(self):
        try:
            async with self.session.get(self.url+'/v1/models', timeout=aiohttp.ClientTimeout(total=4)) as response:
                response.raise_for_status()
                payload = await response.json()
                models = payload['data']
            found = next((m['id'] for m in models if m['id'] == MODEL), None)
            self.backend = dict(ready=found is not None, model=found,
                                stack=payload.get('backend','OpenAI-compatible API'),
                                gpu=payload.get('gpu'),
                                model_revision=payload.get('model_revision'),
                                message='Ready for real HTTP inference' if found else f'Expected model: {MODEL}')
        except (aiohttp.ClientError, asyncio.TimeoutError, KeyError, ValueError):
            self.backend = dict(ready=False, model=None, message='Cannot reach the configured model server. Start the backend or open its SSH tunnel, then reconnect.')
        return self.backend

    def models(self, seed):
        result, hashes = [], {}
        for kind in ('dqn','selector'):
            p = self.artifacts/f'{kind}-seed{seed}-best.npz'
            model, metadata = DQN.load(p, feature_names=FEATURES)
            if metadata.get('kind') != kind or metadata.get('seed') != seed or metadata.get('plan_sha256') != self.plan_hash:
                raise ValueError('Checkpoint kind, seed or plan hash does not match')
            result.append(model)
            hashes[kind] = hashlib.sha256(p.read_bytes()).hexdigest()
        return result, hashes

    async def execute(self, config, models, hashes):
        run_dir = self.output/self.state['id']
        run_dir.mkdir(parents=True, exist_ok=False)
        snapshots = []
        def progress(snapshot):
            snapshots.append(snapshot)
            self.publish(**snapshot)
            if snapshot['errors']:
                raise RuntimeError('A backend request failed. Demo stopped; inspect the saved status before retrying.')
        case = workload(self.plan,config['requests'],config['pattern'])
        metadata = dict(ab_id=config.get('ab_id'), policy=config['policy'], seed=config['seed'], pattern=config['pattern'],
                        requests=config['requests'], horizon_s=case['horizon_s'],
                        feature_horizon_s=case.get('feature_horizon_s',case['horizon_s']), slo_s=5.,
                        max_inflight=32, max_run_seconds=self.max_seconds,
                        model=MODEL, plan_sha256=self.plan_hash, checkpoints=hashes,
                        backend=dict(self.backend),
                        learning_updates=0, synthetic_token_prompts=True,
                        comparison_scope=('First 20 seconds of the original 8x trace; original episode clock normalization; not a full benchmark' if config['pattern']=='trace20' else 'Previously inspected peak-heavy test trace at 8x; fresh GPU inference' if config['pattern']=='trace8' else 'Interactive pulse demonstration'))
        (run_dir/'config.json').write_text(json.dumps(metadata,indent=2)+'\n',encoding='utf8')
        actor = Actor(config['policy'], models[0], selector=models[1])
        env = RealAdmission(self.session, self.url, MODEL, max_inflight=32,
                            slo_s=5., retry_s=.25, max_defers=20, timeout_s=min(120,self.max_seconds))
        try:
            result = await asyncio.wait_for(env.run(case,
                                                   actor, progress=progress), timeout=self.max_seconds)
            result.update(metadata)
            (run_dir/'result.json').write_text(json.dumps(result)+'\n',encoding='utf8')
            summary = dict(id=self.state['id'], ab_id=config.get('ab_id'), policy=config['policy'], seed=config['seed'], pattern=config['pattern'], requests=len(case['requests']), attainment=result['attainment'], on_time=result['on_time'], dropped=result['drops'], errors=result['errors'], p95_latency_s=result['p95_latency_s'], elapsed_s=result['elapsed_s'], switches=self.state['switches'])
            self.completed_runs.append(summary)
            self.publish(phase='complete', comparison=self.completed_runs[-12:], final_attainment=result['attainment'],
                         p95_latency_s=result['p95_latency_s'], message='Real-request run completed. No learning updates were performed.')
        except asyncio.CancelledError:
            self.publish(phase='cancelled', cancelled_inflight=self.state['inflight'], inflight=0,
                         message='Run stopped. Outstanding client requests were cancelled; the model server remains running.')
        except asyncio.TimeoutError:
            self.publish(phase='failed', inflight=0,
                         message=f'Run reached the {self.max_seconds}-second limit. Client requests were cancelled; the model server remains running.')
        except Exception as error:
            self.publish(phase='failed', inflight=0, message=str(error) or type(error).__name__)
        finally:
            (run_dir/'telemetry.jsonl').write_text(''.join(json.dumps(s)+'\n' for s in snapshots),encoding='utf8')
            (run_dir/'status.json').write_text(json.dumps(self.state,indent=2)+'\n',encoding='utf8')

    def begin(self, config, *, ab_active=False, ab_stage=None):
        self.state = dict(phase='running', id=dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:6],
                          **config, ab_active=ab_active, ab_stage=ab_stage,
                          comparison=self.completed_runs[-12:], elapsed_s=0, total=config['requests'],
                          arrived=0, queued=0, inflight=0, admitted=0, completed=0, on_time=0,
                          dropped=0, defer_decisions=0, errors=0, mode=0, switches=0,
                          recent_rps=0, reference_rps=0)
        self.publish()

    async def execute_ab(self, config, models, hashes):
        try:
            for stage, policy in enumerate(('learned','fcfs'), 1):
                if stage == 2:
                    # First episode has drained. Keep the shared controller reserved.
                    await asyncio.sleep(AB_PAUSE_S)
                    self.begin(dict(config, policy=policy), ab_active=True, ab_stage=stage)
                await self.execute(dict(config, policy=policy), models, hashes)
                if self.state['phase'] != 'complete':
                    break
        except asyncio.CancelledError:
            self.publish(phase='cancelled', message='A/B comparison stopped; no further leg will start.')
        finally:
            self.publish(ab_active=False)


DEMO_KEY = web.AppKey('demo', Demo)


def create_app(base_url='http://127.0.0.1:8000', artifacts=None, output=None, max_seconds=180,
               allowed_origin=None, control_token=None):
    demo = Demo(base_url, artifacts or ROOT/'repro/real-backend-seed7/artifacts/six-seeds',
                output or ROOT/'results/runs/live-learned-demo', max_seconds, os.getenv('TRIAGE_API_KEY'))
    if not 1 <= max_seconds <= 900:
        raise ValueError('max_seconds must be between 1 and 900')
    allowed_origin = allowed_origin or os.getenv('TRIAGE_DEMO_ORIGIN')
    control_token = control_token or os.getenv('TRIAGE_DEMO_TOKEN')
    if allowed_origin and (not control_token or len(control_token) < 32):
        raise ValueError('Remote controls require TRIAGE_DEMO_TOKEN with at least 32 characters')

    def cors_headers(request):
        if allowed_origin and request.headers.get('Origin') == allowed_origin:
            return {'Access-Control-Allow-Origin':allowed_origin, 'Vary':'Origin',
                    'Access-Control-Allow-Headers':'Authorization, Content-Type',
                    'Access-Control-Allow-Methods':'GET, POST, OPTIONS'}
        return {}

    @web.middleware
    async def access(request, handler):
        if not request.path.startswith('/api/'):
            return await handler(request)
        origin = request.headers.get('Origin')
        if allowed_origin and origin and origin != allowed_origin:
            raise web.HTTPForbidden(text='Origin is not allowed')
        if request.method == 'OPTIONS':
            return web.Response(status=204, headers=cors_headers(request))
        if control_token and not secrets.compare_digest(request.headers.get('Authorization',''), 'Bearer '+control_token):
            return web.Response(status=401,text='A valid demo access key is required',headers=cors_headers(request))
        try:
            response = await handler(request)
        except web.HTTPException as error:
            error.headers.update(cors_headers(request))
            raise
        if not response.prepared:
            response.headers.update(cors_headers(request))
        return response

    app = web.Application(client_max_size=4096, middlewares=[access])
    app[DEMO_KEY] = demo

    async def context(app):
        headers = {'Authorization':'Bearer '+demo.api_key} if demo.api_key else {}
        async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(keepalive_timeout=1.),
                                         timeout=aiohttp.ClientTimeout(total=None), headers=headers) as session:
            demo.session = session
            yield
            if demo.task and not demo.task.done():
                demo.task.cancel()
                try:
                    await demo.task
                except asyncio.CancelledError:
                    pass
    app.cleanup_ctx.append(context)

    async def shutdown(app):
        for task in list(demo.streams):
            task.cancel()
        await asyncio.gather(*list(demo.streams), return_exceptions=True)
    app.on_shutdown.append(shutdown)

    def same_origin(request):
        origin = request.headers.get('Origin')
        if origin and origin != allowed_origin and urlsplit(origin).netloc != request.host:
            raise web.HTTPForbidden(text='Cross-origin controls are not allowed')

    async def health(request):
        backend = await demo.probe()
        return web.json_response(dict(backend=backend, run=demo.state, seeds=list(SEEDS), max_requests=2000, supports_comparison=True, supports_ab=True, completed_runs=demo.completed_runs[-12:]))

    async def options(request):
        return web.Response(status=204)

    async def snapshots(request):
        try:
            since = int(request.query.get('since','-1'))
        except ValueError:
            raise web.HTTPBadRequest(text='Invalid sequence')
        history = list(demo.recent_events)
        if not history or since > demo.seq:
            history = [dict(seq=demo.seq,run=demo.state,backend=demo.backend)]
        return web.json_response({'events':[event for event in history if event['seq']>since] if since<=demo.seq else history},headers={'Cache-Control':'no-store'})

    async def start(request):
        same_origin(request)
        try:
            config = await request.json()
        except (ValueError, UnicodeDecodeError):
            raise web.HTTPBadRequest(text='Expected JSON controls')
        if not isinstance(config, dict):
            raise web.HTTPBadRequest(text='Expected an object')
        seed, count, pattern = config.get('seed',27), config.get('requests',1000), config.get('pattern','pulse')
        policy = config.get('policy','learned')
        if pattern in ('trace8','trace20'):
            count = len(workload(demo.plan,1000,pattern)['requests'])
        if policy not in ('fcfs','learned','burst','ab') or type(seed) is not int or seed not in SEEDS or type(count) is not int or (pattern not in ('trace8','trace20') and not 20 <= count <= 2000) or pattern not in ('pulse','steady','trace8','trace20'):
            raise web.HTTPBadRequest(text='Choose a saved seed, 20–2000 requests, and pulse or steady traffic')
        async with demo.lock:
            if demo.task and not demo.task.done():
                raise web.HTTPConflict(text='A run is already active')
            models, hashes = demo.models(seed)
            if not (await demo.probe())['ready']:
                raise web.HTTPServiceUnavailable(text=demo.backend['message'])
            config = dict(seed=seed, requests=count, pattern=pattern, policy=policy)
            if policy == 'ab':
                config.update(policy='learned', ab_id=uuid.uuid4().hex)
                demo.begin(config, ab_active=True, ab_stage=1)
                demo.task = asyncio.create_task(demo.execute_ab(config,models,hashes))
            else:
                demo.begin(config)
                demo.task = asyncio.create_task(demo.execute(config,models,hashes))
        return web.json_response(demo.state, status=202)

    async def stop(request):
        same_origin(request)
        if demo.task and not demo.task.done():
            demo.task.cancel()
            try:
                await demo.task
            except asyncio.CancelledError:
                demo.publish(phase='cancelled', inflight=0, message='Run stopped before inference began.')
        demo.publish(ab_active=False)
        return web.json_response(demo.state)

    async def events(request):
        stream = web.StreamResponse(headers={'Content-Type':'text/event-stream','Cache-Control':'no-cache','X-Accel-Buffering':'no', **cors_headers(request)})
        await stream.prepare(request)
        queue = asyncio.Queue(maxsize=128)
        demo.listeners.add(queue)
        task = asyncio.current_task()
        demo.streams.add(task)
        queue.put_nowait(dict(seq=demo.seq, run=demo.state, backend=demo.backend))
        try:
            while True:
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=10)
                    await stream.write(('data: '+json.dumps(event)+'\n\n').encode())
                except asyncio.TimeoutError:
                    await stream.write(b': heartbeat\n\n')
        except (ConnectionError, asyncio.CancelledError):
            pass
        finally:
            demo.listeners.discard(queue)
            demo.streams.discard(task)
        return stream

    async def asset(request):
        name = request.match_info.get('name') or 'live.html'
        if name not in ('live.html','live.js','live.css','styles.css'):
            raise web.HTTPNotFound()
        return web.FileResponse(ROOT/'dashboard'/name, headers={'Cache-Control':'no-cache'})

    app.router.add_get('/api/health',health)
    app.router.add_get('/api/snapshots',snapshots)
    app.router.add_route('OPTIONS','/api/{name}',options)
    app.router.add_post('/api/run',start)
    app.router.add_post('/api/stop',stop)
    app.router.add_get('/api/events',events)
    app.router.add_get('/',asset)
    app.router.add_get('/{name}',asset)
    return app


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-url',default=os.getenv('TRIAGE_BASE_URL','http://127.0.0.1:8000'))
    parser.add_argument('--port',type=int,default=4174)
    parser.add_argument('--max-run-seconds',type=int,default=180)
    args = parser.parse_args()
    web.run_app(create_app(args.base_url,max_seconds=args.max_run_seconds),host='127.0.0.1',port=args.port)

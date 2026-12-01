import asyncio
import json
import time

import pytest

aiohttp = pytest.importorskip('aiohttp')
from aiohttp import web
from experiments.real_backend_probe import request


def probe(*, include_usage=True, status=200):
    async def scenario():
        async def completion(req):
            if status != 200:
                return web.Response(status=status, text='backend failed')
            response = web.StreamResponse(headers={'Content-Type': 'text/event-stream'})
            await response.prepare(req)
            # Exercise a JSON event split across transport writes, an empty
            # chunk, and a final usage-only event with no choices.
            items = [{'choices': [{'text': ''}]}, {'choices': [{'text': 'hello'}]}]
            if include_usage:
                items.append({'choices': [], 'usage': {'completion_tokens': 32}})
            payload = ''.join('data: '+json.dumps(item)+'\n\n' for item in items)
            await response.write(payload[:17].encode())
            await asyncio.sleep(.01)
            await response.write(payload[17:].encode())
            await response.write(b'data: [DONE]\n\n')
            return response

        app = web.Application()
        app.router.add_post('/v1/completions', completion)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, '127.0.0.1', 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        try:
            async with aiohttp.ClientSession() as session:
                return await request(session, f'http://127.0.0.1:{port}',
                                     'test', 1, .01, time.perf_counter(), 32)
        finally:
            await runner.cleanup()
    return asyncio.run(scenario())


def test_stream_usage_and_timing():
    row = probe()
    assert row['error'] is None
    assert row['usage']['completion_tokens'] == 32
    assert row['completion_chunks'] == 1
    assert row['completion_s'] >= row['first_token_s'] >= row['sent_s'] >= row['arrival_s']
    assert row['ttft_s'] >= 0


def test_missing_usage_is_not_counted_as_success():
    assert probe(include_usage=False)['error'] is not None


def test_http_error_is_not_counted_as_success():
    assert probe(status=503)['error'].startswith('ClientResponseError:')

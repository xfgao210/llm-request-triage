"""Wall-clock streaming probe of a local OpenAI-compatible LLM backend.

This validates the backend and records a baseline; it does not run the DQN or
simulate GPU/KV state. Requests use synthetic text, not private user prompts.
"""
import argparse
import asyncio
import json
import time
from pathlib import Path

import aiohttp


async def request(session, base_url, model, request_id, arrival, origin, tokens):
    # Some event loops wake timers slightly early (notably on Windows).
    while (remaining := origin + arrival - time.perf_counter()) > 0:
        await asyncio.sleep(remaining)
    sent = time.perf_counter() - origin
    first = None
    count = 0
    usage = None
    error = None
    try:
        async with session.post(base_url + '/v1/completions', json={
            'model': model, 'prompt': 'Explain request scheduling in simple terms. ',
            'temperature': 0, 'max_tokens': tokens, 'ignore_eos': True,
            'stream': True, 'stream_options': {'include_usage': True},
        }) as response:
            response.raise_for_status()
            async for raw in response.content:
                line = raw.decode().strip()
                if not line.startswith('data: ') or line == 'data: [DONE]':
                    continue
                item = json.loads(line[6:])
                if item.get('usage'):
                    usage = item['usage']
                for choice in item.get('choices', []):
                    if choice.get('text'):
                        if first is None:
                            first = time.perf_counter() - origin
                        count += 1
        if first is None or not usage or usage.get('completion_tokens') != tokens:
            raise RuntimeError('Missing generated text, usage, or requested token count')
    except Exception as exc:
        error = f'{type(exc).__name__}: {exc}'
    completion = time.perf_counter() - origin
    return dict(request_id=request_id, arrival_s=arrival, sent_s=sent,
                launch_lag_s=sent-arrival, first_token_s=first,
                ttft_s=None if first is None else first-arrival,
                completion_s=completion, latency_s=completion-arrival,
                completion_chunks=count, usage=usage, error=error)


def percentile(values, fraction):
    """Nearest-rank percentile."""
    import math
    return sorted(values)[max(0, math.ceil(len(values)*fraction)-1)] if values else None


async def run(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    timeout = aiohttp.ClientTimeout(total=120)
    connector = aiohttp.TCPConnector(limit=0)
    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
        async with session.get(args.base_url + '/v1/models') as response:
            response.raise_for_status()
            models = await response.json()
        model = models['data'][0]['id']
        warmup = await request(session, args.base_url, model, 'warmup', 0,
                               time.perf_counter(), args.tokens)
        if warmup['error']:
            raise RuntimeError(warmup['error'])
        trials = []
        for rps in args.rates:
            origin = time.perf_counter()
            count = max(1, round(args.duration*rps))
            rows = await asyncio.gather(*[
                request(session, args.base_url, model, i, i/rps, origin, args.tokens)
                for i in range(count)
            ])
            async with session.get(args.base_url + '/metrics') as response:
                response.raise_for_status()
                metrics = await response.text()
            successful = [r for r in rows if r['error'] is None]
            elapsed = time.perf_counter()-origin
            trials.append(dict(rps=rps, offered_duration_s=args.duration,
                elapsed_s=elapsed, requests=count, successes=len(successful),
                errors=count-len(successful),
                p50_latency_s=percentile([r['latency_s'] for r in successful], .5),
                p95_latency_s=percentile([r['latency_s'] for r in successful], .95),
                p95_ttft_s=percentile([r['ttft_s'] for r in successful], .95),
                max_launch_lag_s=max(r['launch_lag_s'] for r in rows),
                rows=rows, backend_metrics=metrics))
            print(json.dumps({k:v for k,v in trials[-1].items()
                              if k not in ('rows','backend_metrics')}), flush=True)
    result = dict(kind='real_backend_streaming_probe', model=model,
                  policy='backend_default_fcfs', synthetic_prompt=True,
                  forced_output_tokens=args.tokens, warmup=warmup, trials=trials)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    if any(t['errors'] for t in trials):
        raise RuntimeError('Probe had failed requests; see saved results')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-url', default='http://127.0.0.1:8000')
    parser.add_argument('--duration', type=float, default=10)
    parser.add_argument('--rates', type=float, nargs='+', default=[2, 8, 32])
    parser.add_argument('--tokens', type=int, default=32)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    import math
    if not math.isfinite(args.duration) or args.duration <= 0 or args.tokens <= 0:
        parser.error('duration and tokens must be positive and finite')
    if any(not math.isfinite(r) or r <= 0 for r in args.rates):
        parser.error('rates must be finite and positive')
    asyncio.run(run(args))

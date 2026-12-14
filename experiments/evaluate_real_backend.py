"""Replay frozen real-backend checkpoints without training either policy."""
import argparse
import asyncio
import datetime as dt
import hashlib
import json
from pathlib import Path
import random

import aiohttp

from llm_triage.backends.admission import FEATURES, RealAdmission
from experiments.train_real_backend import Training, scaled, write_json
from llm_triage.rl.dqn import DQN


class Evaluation(Training):
    def __init__(self, args):
        # Check checkpoint provenance before making requests or creating output.
        plan_hash = hashlib.sha256(args.plan.read_bytes()).hexdigest()
        self.frozen = []
        for kind in ('dqn', 'selector'):
            path = args.checkpoints / f'{kind}-seed{args.seed}-best.npz'
            model, metadata = DQN.load(path, feature_names=FEATURES)
            if (metadata.get('kind') != kind or metadata.get('seed') != args.seed
                    or metadata.get('plan_sha256') != plan_hash):
                raise ValueError(f'Checkpoint kind, seed or plan hash mismatch: {path}')
            self.frozen.append(model)
        super().__init__(args)

    async def run(self):
        dqn, selector = self.frozen
        policies = ['fcfs', 'dqn', 'burst', 'learned']
        random.Random(self.args.seed).shuffle(policies)
        idle_timeout = self.plan.get('continuation', {}).get('client_keepalive_timeout_s',15.)
        connector = aiohttp.TCPConnector(keepalive_timeout=idle_timeout)
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None), connector=connector) as session:
            async with session.get(self.args.base_url+'/v1/models') as response:
                response.raise_for_status()
                model_name = (await response.json())['data'][0]['id']
            if model_name != 'Qwen/Qwen2.5-0.5B-Instruct':
                raise ValueError(f'Expected Qwen/Qwen2.5-0.5B-Instruct, got {model_name}')
            env = RealAdmission(session, self.args.base_url, model_name,
                                slo_s=self.plan['slo_s'], max_inflight=self.plan['max_inflight'],
                                retry_s=self.plan.get('retry_s', .25),
                                max_defers=self.plan.get('max_defers', 20),
                                timeout_s=self.plan.get('request_timeout_s', 600.))
            write_json(self.output/'provenance.json', dict(
                self.metadata, evaluation_only=True, checkpoint_seed=self.args.seed,
                client_keepalive_timeout_s=idle_timeout,
                policy_order=policies, multipliers=self.args.multipliers,
                model=model_name, expected_model_revision='7ae557604adf67be50417f59c2c2f167def9a775',
                revision_verified_by_api=False, test_previously_used=True,
                checkpoints={kind: hashlib.sha256((self.args.checkpoints /
                    f'{kind}-seed{self.args.seed}-best.npz').read_bytes()).hexdigest()
                    for kind in ('dqn', 'selector')}))
            # Sanity check uses training arrivals, never test requests.
            source = next(c for c in self.plan['cases'] if c['split'] == 'train')
            smoke = dict(source, horizon_s=3., multiplier=1., requests=[
                dict(r, arrival_s=i*.05) for i, r in enumerate(source['requests'][:3])])
            await self.episode(env, smoke, 'fcfs', stage='smoke', seed=0)
            if not self.args.smoke_only:
                for case in (c for c in self.plan['cases'] if c['split'] == 'test'):
                    for multiplier in self.args.multipliers:
                        for policy in policies:
                            await self.episode(env, scaled(case, multiplier), policy, dqn,
                                               selector, stage='frozen_test', seed=self.args.seed)
        self.status.update(state='complete', completed=True)
        write_json(self.output/'status.json', self.status)


async def main(args):
    evaluation = Evaluation(args)
    try:
        await evaluation.run()
    except BaseException as exc:
        evaluation.status.update(state='stopped', error=f'{type(exc).__name__}: {exc}')
        write_json(evaluation.output/'status.json', evaluation.status)
        raise


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', type=Path, required=True)
    p.add_argument('--checkpoints', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--seed', type=int, default=7)
    p.add_argument('--multipliers', type=int, nargs='+', choices=[1, 8], default=[8])
    p.add_argument('--smoke-only', action='store_true')
    p.add_argument('--max-hours', type=float, default=1.)
    p.add_argument('--base-url', default='http://127.0.0.1:8000')
    args = p.parse_args()
    if not 0 < args.max_hours <= 10:
        p.error('--max-hours must be in (0, 10]')
    args.deadline = (dt.datetime.now(dt.timezone.utc) +
                     dt.timedelta(hours=args.max_hours)).isoformat()
    asyncio.run(main(args))

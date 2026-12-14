"""Train admission Double-DQN and a mode selector against actual vLLM completions.

No Qwen weight updates. Models use a distinct observation schema from simulator
checkpoints. Validation selects checkpoints; the historical peak test is frozen.
"""
import argparse
import asyncio
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import time

import aiohttp
import numpy as np

from llm_triage.backends.admission import RealAdmission, Actor, FEATURES
from llm_triage.rl.dqn import DQN, ReplayBuffer
from llm_triage.rl.environment import ACTIONS


def write_json(path, data):
    temp = path.with_suffix(path.suffix+'.part')
    temp.write_text(json.dumps(data, indent=2)+'\n', encoding='utf8')
    temp.replace(path)


def scaled(case, multiplier):
    return dict(case, multiplier=multiplier, horizon_s=case['horizon_s']/multiplier,
                requests=[dict(r, arrival_s=r['arrival_s']/multiplier) for r in case['requests']])


class Training:
    def __init__(self, args):
        self.args, self.output = args, args.output
        self.output.mkdir(parents=True, exist_ok=False)
        self.plan = json.loads(args.plan.read_text())
        self.plan_hash = hashlib.sha256(args.plan.read_bytes()).hexdigest()
        self.deadline = dt.datetime.fromisoformat(args.deadline)
        if self.deadline.tzinfo is None:
            raise ValueError('Deadline needs a timezone')
        self.metadata = dict(features=list(FEATURES), actions=[a.value for a in ACTIONS],
                             environment='real_vllm_admission_v1', plan_sha256=self.plan_hash,
                             learning_backend='numpy_cpu', qwen_weights_frozen=True)
        self.counter = 0
        self.status = dict(state='starting', completed=False, plan_sha256=self.plan_hash,
                           deadline=args.deadline, seeds=self.plan['seeds'])
        write_json(self.output/'status.json', self.status)

    def time_left(self):
        return (self.deadline-dt.datetime.now(dt.timezone.utc)).total_seconds()

    def checkpoint(self, model, path, *, kind, seed, episode, score=None):
        temporary = path.with_name(path.stem+'.part.npz')
        model.save(temporary, dict(self.metadata, kind=kind, seed=seed, episode=episode,
                              validation_score=score,
                              mode_actions=['fcfs','frozen_dqn','unused'] if kind == 'selector' else None))
        temporary.replace(path)

    async def episode(self, env, case, policy, model=None, selector=None, *, stage, seed,
                      episode=0, epsilon=0., learner=None):
        # Drain timeout and serialization reserve. Never begin a cohort that cannot fit.
        if self.time_left() < case['horizon_s'] + env.timeout + 60:
            raise TimeoutError('Insufficient wall-clock budget for another complete cohort')
        actor = Actor(policy, model, selector=selector, epsilon=epsilon)
        replay = learner[1] if learner else None
        losses = []
        def observe(state, action, reward, next_state, done, mask, elapsed):
            if learner is None:
                return
            agent, buffer = learner
            buffer.add(state, action, reward, next_state, done, mask, elapsed_s=elapsed)
            if buffer.size >= 256 and buffer.cursor % 4 == 0:
                losses.append(agent.train_batch(buffer.sample(64)))
        self.counter += 1
        tag = f'{self.counter:04d}-{stage}-s{seed}-{policy}'
        print(json.dumps(dict(event='episode_started', tag=tag, split=case['split'],
                              window=case['window'], multiplier=case['multiplier'],
                              requests=len(case['requests']), horizon_s=case['horizon_s'])), flush=True)
        started = time.perf_counter()
        result = await asyncio.wait_for(env.run(case, actor, observe=observe),
                                        timeout=self.time_left()-60)
        result.update(stage=stage, policy=policy, seed=seed, episode=episode,
                      split=case['split'], window=case['window'], multiplier=case['multiplier'],
                      mode_decisions=actor.mode_counts, learning_updates=learner[0].updates if learner else 0,
                      mean_loss=float(np.mean(losses)) if losses else None)
        write_json(self.output/(tag+'.json'), result)
        async with env.session.get(env.base_url+'/metrics') as response:
            response.raise_for_status()
            (self.output/(tag+'.metrics.txt')).write_text(await response.text())
        summary = {k:v for k,v in result.items() if k not in ('rows','decisions')}
        with (self.output/'episodes.jsonl').open('a') as f:
            f.write(json.dumps(summary)+'\n')
        self.status.update(state=stage, last_episode=tag, episodes=self.counter,
                           last_summary=summary, updated_at=dt.datetime.now(dt.timezone.utc).isoformat())
        write_json(self.output/'status.json', self.status)
        print(json.dumps(dict(event='episode_finished', tag=tag, attainment=result['attainment'],
                              errors=result['errors'], seconds=time.perf_counter()-started)), flush=True)
        if result['errors']:
            raise RuntimeError('Backend errors: stop training instead of learning from infrastructure failure')
        return summary

    async def validation(self, env, model, selector, kind, seed, episode):
        rows = []
        for case in [c for c in self.plan['cases'] if c['split'] == 'validation']:
            rows.append(await self.episode(env, scaled(case,8), 'learned' if kind == 'selector' else 'dqn',
                                           model, selector, stage='selection', seed=seed, episode=episode))
        return sum(r['on_time'] for r in rows)/sum(r['arrivals'] for r in rows)

    async def train(self, env, seed, kind, frozen=None):
        model = DQN(seed=seed+(1000 if kind == 'selector' else 0), hidden=32,
                    gamma=.99, discount_mode='elapsed_time', feature_names=FEATURES)
        buffer = ReplayBuffer(50_000, seed, include_elapsed_time=True, feature_count=len(FEATURES))
        cases = [c for c in self.plan['cases'] if c['split'] == 'train']
        random.Random(seed).shuffle(cases)
        count = self.plan['selector_episodes' if kind == 'selector' else 'dqn_episodes']
        frequency = 4 if kind == 'selector' else 6
        best_score, best_path = -1., self.output/f'{kind}-seed{seed}-best.npz'
        for i in range(count):
            case = scaled(cases[i%len(cases)], self.plan['train_multipliers'][i%3])
            await self.episode(env, case, 'learned' if kind == 'selector' else 'dqn',
                               frozen if kind == 'selector' else model,
                               model if kind == 'selector' else None, stage='train_'+kind,
                               seed=seed, episode=i+1, epsilon=.3-.25*i/max(1,count-1),
                               learner=(model,buffer))
            self.checkpoint(model, self.output/f'{kind}-seed{seed}-latest.npz',
                            kind=kind,seed=seed,episode=i+1)
            if (i+1)%frequency == 0 or i+1 == count:
                score = await self.validation(env, frozen if kind == 'selector' else model,
                                              model if kind == 'selector' else None,kind,seed,i+1)
                if score > best_score:
                    best_score = score
                    self.checkpoint(model,best_path,kind=kind,seed=seed,episode=i+1,score=score)
        return DQN.load(best_path, feature_names=FEATURES)[0]

    def restore_completed_seed(self, seed, source):
        """Reuse only a fully trained/selected seed; never resume partial optimizer state."""
        source = self.args.plan.parent / source['path']
        old_plan = json.loads((source/'plan.json').read_text())
        excluded = {'seeds', 'recovery', 'continuation'}
        if ({k:v for k,v in old_plan.items() if k not in excluded} !=
                {k:v for k,v in self.plan.items() if k not in excluded}):
            raise ValueError('Restored seed has a different workload or learning protocol')
        rows = [json.loads(x) for x in (source/'results/episodes.jsonl').read_text().splitlines()]
        rows = [r for r in rows if r['seed'] == seed and r['stage'] in
                ('train_dqn', 'train_selector', 'selection')]
        for stage, count in [('train_dqn', self.plan['dqn_episodes']),
                             ('train_selector', self.plan['selector_episodes'])]:
            if sorted(r['episode'] for r in rows if r['stage'] == stage) != list(range(1,count+1)):
                raise ValueError('Cannot restore an incompletely trained seed')
        if any(r['errors'] for r in rows):
            raise ValueError('Cannot restore training episodes with request errors')
        models = []
        for kind in ('dqn', 'selector'):
            path = source/'results'/f'{kind}-seed{seed}-best.npz'
            model, metadata = DQN.load(path, feature_names=FEATURES)
            parent_hash = hashlib.sha256((source/'plan.json').read_bytes()).hexdigest()
            if (metadata.get('seed') != seed or metadata.get('kind') != kind or
                    metadata.get('plan_sha256') != parent_hash):
                raise ValueError('Restored checkpoint seed/kind mismatch')
            model.save(self.output/path.name, dict(metadata,plan_sha256=self.plan_hash,
                restored_from_plan_sha256=parent_hash,
                restored_from_archive_sha256=self.plan['continuation']['parent_archive_sha256']))
            models.append(model)
        keys = ('stage','policy','episode','window','split','multiplier')
        details = {}
        for path in (source/'results').glob(f'*-s{seed}-*.json'):
            detail = json.loads(path.read_text())
            key = tuple(detail[k] for k in keys)
            if key in details:
                raise ValueError('Duplicate restored episode detail')
            details[key] = (path,detail)
        for row in rows:
            key = tuple(row[k] for k in keys)
            if key not in details:
                raise ValueError('Missing restored episode detail')
            original,detail = details[key]
            self.counter += 1
            tag = f'{self.counter:04d}-{row["stage"]}-s{seed}-{row["policy"]}'
            detail['restored_from_archive_sha256'] = self.plan['continuation']['parent_archive_sha256']
            write_json(self.output/(tag+'.json'), detail)
            metric = original.with_suffix('.metrics.txt')
            if metric.exists():
                shutil.copyfile(metric, self.output/(tag+'.metrics.txt'))
            with (self.output/'episodes.jsonl').open('a') as f:
                f.write(json.dumps(dict(row, restored_from_archive_sha256=
                    self.plan['continuation']['parent_archive_sha256']))+'\n')
        print(json.dumps(dict(event='restored_completed_seed', seed=seed, episodes=len(rows))),flush=True)
        return tuple(models)

    async def run(self):
        idle_timeout = self.plan.get('continuation', {}).get('client_keepalive_timeout_s',15.)
        connector = aiohttp.TCPConnector(keepalive_timeout=idle_timeout)
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None), connector=connector) as session:
            async with session.get(self.args.base_url+'/v1/models') as response:
                response.raise_for_status(); models = await response.json()
            model_name = models['data'][0]['id']
            env = RealAdmission(session,self.args.base_url,model_name,
                                slo_s=self.plan['slo_s'],max_inflight=self.plan['max_inflight'],
                                retry_s=self.plan.get('retry_s',.25),
                                max_defers=self.plan.get('max_defers',20),
                                timeout_s=self.plan.get('request_timeout_s',600.))
            write_json(self.output/'provenance.json',dict(self.metadata,model=model_name,
                       model_revision='7ae557604adf67be50417f59c2c2f167def9a775',
                       plan={k:v for k,v in self.plan.items() if k != 'cases'},
                       synthetic_token_prompts=True, requested_lengths_from_trace=True,
                       drop_cap='floor(arrivals_so_far/20)', rewards=dict(on_time=1.,late_or_error=-1.,
                       drop=-.2,defer_per_second=-.02), min_mode_dwell_s=2.,
                       test_previously_used=True, client_keepalive_timeout_s=idle_timeout,
                       continuation=self.plan.get('continuation')))
            # Use only training arrivals for the startup sanity check; do not tune on test data.
            source = next(c for c in self.plan['cases'] if c['split']=='train')
            smoke = dict(source,horizon_s=3.,multiplier=1.,requests=[dict(r,arrival_s=i*.05)
                         for i,r in enumerate(source['requests'][:min(16,len(source['requests']))])])
            await self.episode(env,smoke,'fcfs',stage='smoke',seed=0)
            frozen = {}
            for seed in self.plan['seeds']:
                restored = self.plan.get('continuation', {}).get('completed_seeds', {}).get(str(seed))
                if restored:
                    dqn, selector = self.restore_completed_seed(seed,restored)
                else:
                    dqn = await self.train(env,seed,'dqn')
                    selector = await self.train(env,seed,'selector',frozen=dqn)
                frozen[seed] = (dqn,selector)
            # Every seed is trained/selected before any test replay is consumed.
            for split in ('validation','test'):
                for seed,(dqn,selector) in frozen.items():
                    policies = ['fcfs','dqn','burst','learned']
                    random.Random(seed).shuffle(policies)
                    for case in [c for c in self.plan['cases'] if c['split']==split]:
                        for multiplier in ([8] if split=='validation' else self.plan['evaluation_multipliers']):
                            for policy in policies:
                                await self.episode(env,scaled(case,multiplier),policy,dqn,selector,
                                                   stage='frozen_'+split,seed=seed)
            confirmation = self.plan.get('continuation', {}).get('confirm_seed7_8x')
            if confirmation:
                source = self.args.plan.parent / confirmation['path']
                dqn = DQN.load(source/'dqn-seed7-best.npz',feature_names=FEATURES)[0]
                selector = DQN.load(source/'selector-seed7-best.npz',feature_names=FEATURES)[0]
                policies = ['fcfs','dqn','burst','learned']
                random.Random(7).shuffle(policies)
                for case in (c for c in self.plan['cases'] if c['split']=='test'):
                    for policy in policies:
                        await self.episode(env,scaled(case,8),policy,dqn,selector,
                                           stage='transport_confirmation',seed=7)
        self.status.update(state='complete',completed=True)
        write_json(self.output/'status.json',self.status)


async def main(args):
    training = Training(args)
    try:
        await training.run()
    except BaseException as exc:
        training.status.update(state='stopped',error=f'{type(exc).__name__}: {exc}')
        write_json(training.output/'status.json',training.status)
        raise


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--deadline',required=True)
    p.add_argument('--base-url',default='http://127.0.0.1:8000')
    asyncio.run(main(p.parse_args()))

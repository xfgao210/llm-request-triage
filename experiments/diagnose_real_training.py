"""Bounded recovery check of the failed training cohort; not a resumed study."""
import asyncio
import json
from pathlib import Path
import time

import aiohttp

from llm_triage.backends.admission import RealAdmission, Actor, FEATURES
from experiments.train_real_backend import scaled
from llm_triage.rl.dqn import DQN, ReplayBuffer


async def main():
    plan=json.loads(Path('plan.json').read_text())
    case=scaled(next(c for c in plan['cases'] if c['split']=='train' and c['window']==2953),8)
    agent,meta=DQN.load('results/dqn-seed7-latest.npz',feature_names=FEATURES)
    replay=ReplayBuffer(50_000,7,include_elapsed_time=True,feature_count=len(FEATURES))
    durations=[]
    def observe(s,a,r,ns,done,mask,elapsed):
        replay.add(s,a,r,ns,done,mask,elapsed_s=elapsed)
        if replay.size>=256 and replay.cursor%4==0:
            start=time.perf_counter();agent.train_batch(replay.sample(64))
            durations.append(time.perf_counter()-start)
    result=dict(kind='bounded_recovery_diagnostic',source_checkpoint_episode=meta['episode'],
                optimizer_and_replay_reinitialized=True,request_logging_disabled=True,
                uvicorn_access_logging_disabled=True,cases=[])
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None)) as session:
        async with session.get('http://127.0.0.1:8000/v1/models') as r:
            r.raise_for_status();model=(await r.json())['data'][0]['id']
        env=RealAdmission(session,'http://127.0.0.1:8000',model,timeout_s=600)
        for policy in ('dqn','fcfs'):
            started=time.perf_counter()
            try:
                run=await asyncio.wait_for(env.run(case,Actor(policy,agent,epsilon=.3-.25*8/17),
                    observe=observe if policy=='dqn' else None),timeout=240)
                result['cases'].append(dict(policy=policy,**run))
                print(json.dumps({k:v for k,v in result['cases'][-1].items()
                                  if k not in ('rows','decisions')}),flush=True)
            except Exception as exc:
                result['cases'].append(dict(policy=policy,error=f'{type(exc).__name__}: {exc}',
                                           elapsed_s=time.perf_counter()-started))
                break
            finally:
                result.update(learning_updates=agent.updates,
                              maximum_update_s=max(durations,default=0.),
                              mean_update_s=sum(durations)/max(1,len(durations)))
                Path('recovery-diagnostic.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    asyncio.run(main())

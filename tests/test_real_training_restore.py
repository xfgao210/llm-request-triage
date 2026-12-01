import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from experiments.train_real_backend import Training
from experiments.real_admission import FEATURES
from llm_triage.rl.dqn import DQN
from llm_triage.rl.environment import ACTIONS


def test_restore_only_complete_seed_with_same_weights_and_parent_provenance(tmp_path):
    source=tmp_path/'inherited/seed17'
    (source/'results').mkdir(parents=True)
    plan=dict(seeds=[17,27],dqn_episodes=1,selector_episodes=1,cases=[])
    (source/'plan.json').write_text(json.dumps(plan))
    parent=hashlib.sha256((source/'plan.json').read_bytes()).hexdigest()
    for kind in ('dqn','selector'):
        DQN(seed=17,feature_names=FEATURES).save(source/'results'/f'{kind}-seed17-best.npz',dict(
            features=list(FEATURES),actions=[a.value for a in ACTIONS],kind=kind,seed=17,
            plan_sha256=parent))
    rows=[]
    for i,stage in enumerate(['train_dqn','train_selector','selection','selection']):
        row=dict(stage=stage,seed=17,policy='learned' if stage=='train_selector' else 'dqn',
                 episode=1,errors=0,window=i,split='train' if stage.startswith('train') else 'validation',
                 multiplier=1)
        rows.append(row)
        (source/'results'/f'{i:04d}-{stage}-s17-{row["policy"]}.json').write_text(json.dumps(row))
    (source/'results/episodes.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    plan['continuation']=dict(parent_archive_sha256='parent-archive',client_keepalive_timeout_s=1.)
    path=tmp_path/'plan.json';path.write_text(json.dumps(plan))
    args=argparse.Namespace(plan=path,output=tmp_path/'output',base_url='',
        deadline=(dt.datetime.now(dt.timezone.utc)+dt.timedelta(hours=1)).isoformat())
    training=Training(args)
    training.restore_completed_seed(17,dict(path='inherited/seed17'))
    assert training.counter==4
    for kind in ('dqn','selector'):
        old,_=DQN.load(source/'results'/f'{kind}-seed17-best.npz',feature_names=FEATURES)
        new,metadata=DQN.load(args.output/f'{kind}-seed17-best.npz',feature_names=FEATURES)
        assert all(np.array_equal(old.params[k],new.params[k]) for k in old.params)
        assert metadata['plan_sha256']==training.plan_hash
        assert metadata['restored_from_plan_sha256']==parent
    bad=rows[:-3]
    (source/'results/episodes.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in bad))
    with pytest.raises(ValueError,match='incompletely trained'):
        training.restore_completed_seed(17,dict(path='inherited/seed17'))

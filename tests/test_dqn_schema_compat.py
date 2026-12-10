"""Keep simulator/ranker and real-backend checkpoint interfaces compatible."""
import numpy as np
import pytest

from llm_triage.rl.dqn import DQN, ReplayBuffer, FEATURES
from llm_triage.rl.environment import ACTIONS
from llm_triage.rl.observation import RANKED_FEATURE_NAMES
from experiments.real_admission import FEATURES as BACKEND_FEATURES


@pytest.mark.parametrize('schema,keyword', [
    (FEATURES,'features'), (RANKED_FEATURE_NAMES,'features'),
    (BACKEND_FEATURES,'feature_names'),
])
def test_checkpoint_roundtrip_preserves_all_three_protocols(tmp_path,schema,keyword):
    model=DQN(seed=27,**{keyword:schema})
    metadata=dict(features=list(schema),actions=[a.value for a in ACTIONS])
    path=tmp_path/'model.npz';model.save(path,metadata)
    kwargs={'feature_names':schema} if keyword=='feature_names' else {}
    restored,_=DQN.load(path,**kwargs)
    assert restored.features==restored.feature_names==tuple(schema)
    for key in model.params:np.testing.assert_array_equal(model.params[key],restored.params[key])
    if keyword=='feature_names':
        with pytest.raises(ValueError,match='schema'):DQN.load(path)
        with pytest.raises(ValueError,match='schema'):DQN.load(path,feature_names=FEATURES)


def test_conflicting_schema_aliases_are_rejected():
    with pytest.raises(ValueError,match='agree'):
        DQN(features=RANKED_FEATURE_NAMES,feature_names=BACKEND_FEATURES)
    with pytest.raises(ValueError,match='agree'):
        ReplayBuffer(8,27,state_dim=17,feature_count=18)


@pytest.mark.parametrize('kwargs',[{'state_dim':17},{'feature_count':17}])
def test_replay_buffer_dimension_aliases_preserve_transitions(kwargs):
    buffer=ReplayBuffer(8,27,**kwargs)
    state=np.arange(17,dtype=np.float32)
    buffer.add(state,0,1.,state+1,False,np.ones(3,dtype=bool))
    sampled=buffer.sample(1)
    np.testing.assert_array_equal(sampled[0][0],state)
    np.testing.assert_array_equal(sampled[3][0],state+1)

from copy import deepcopy
import datetime as dt
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import root_strategy as root


def sample():
    rng = np.random.default_rng(5)
    names = [f'asset-{i}' for i in range(50)]
    market = dict(date='2024-03-01',active=True,b0={s:.05 for s in names[:20]},
        p6=names[20:30],t2=names[23:33],probability_up=.5,trend=-.032,
        forecasts={s:[-.035,.012] for s in names})
    sessions = [(dt.date(2024,3,1)-dt.timedelta(days=i)).isoformat() for i in range(271,-1,-1)]
    shock = dict(date=market['date'],sessions=sessions,through=sessions[-1],
                 long=[.002]*252+[.038]*20,short=[-.003]*272)
    vec = dict(symbols=names)
    weights = {}
    for s,j in zip(root.MEMBERS,[100,14,81]):
        data = rng.normal(size=(50,129))
        data[:,-1] = [1.]*40+[-1.]*10
        vec[f'x{s}'] = data.tolist()
        p = {}
        for k,n,m in [('proj',32,129),('ffn.0',64,32),('ffn.2',32,64),('output',1,64)]:
            p[k+'.weight'] = (.001*rng.normal(size=(n,m))).tolist()
            p[k+'.bias'] = np.zeros(n).tolist()
        p['output.bias'] = [.1 if s!=42 else -.09]
        for k in ['norm','final_norm']:
            p[k+'.weight'] = [1.]*32
            p[k+'.bias'] = [0.]*32
        weights[s] = dict(seed=s,arm='RESID',chosen=j,objective='ROOT',
                       params=p,scale=[1.]*129,center=[0.]*129)
    return dict(version=root.VERSION,market=market,features=vec,previous=None,shock=shock),weights


def test_replay_and_state():
    q,models = sample()
    before = deepcopy(q)
    z = root.step(q,models)
    assert before==q and root.step(json.loads(json.dumps(q)),models)==z
    assert set(z['targets'])==set(root.ARMS)
    assert z['decision']['choose_long'] and len(z['decision']['tokens'])==50
    assert z['next_state']['positions']==z['targets']['XJOINT']
    assert all(sum(r['weight'] for r in w)==pytest.approx(1.) for w in z['targets'].values())
    with pytest.raises(ValueError):
        root.step(dict(q,previous=z['next_state']),models)
    cash = dict(version=root.VERSION,market=dict(active=False,date='2024-03-08'),
                shock=None,features=None,previous=z['next_state'])
    flat = root.step(cash,models)
    assert flat['next_state']['positions']==[] and all(not a for a in flat['targets'].values())


@pytest.mark.parametrize('bad',['legacy','future','result','duplicate','sessions','duplicate_state','clock','shape'])
def test_only_frozen_information(bad):
    q,models = sample()
    if bad=='legacy':
        q['market']['old_long'] = False
    if bad=='future':
        q['shock']['through'] = '2024-03-02'
    if bad=='result':
        q['net'] = .20
    if bad=='duplicate':
        q['features']['symbols'][0] = q['features']['symbols'][1]
    if bad=='sessions':
        q['shock']['sessions'][3] = q['shock']['sessions'][4]
    if bad=='duplicate_state':
        q['previous'] = root.state('2024-02-22',{(1,'first'):1.})
        q['previous']['positions'] *= 2
    if bad=='clock':
        q['previous'] = root.state('2024-03-04',{})
    if bad=='shape':
        q['features']['x43'].pop()
    with pytest.raises(ValueError):
        root.step(q,models)
    with pytest.raises(ValueError):
        root.parse('{"balance":1,"balance":2}')

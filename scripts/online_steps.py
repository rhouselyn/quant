"""Train-only trajectories, then causal, squared-probability performance aggregation."""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
import torch

import adaptive_members as clock
from brier_readout import Layer

SEEDS = (42,43,44)
RULES = ('PREFIX','W5','M1','W4','W1')
STEPS = 100


def training_only(p):
    with np.load(p,allow_pickle=False) as f:
        base = f['base']
        raw,y,w = f['aug_x'],f['aug_y'],f['aug_w']
        np.testing.assert_array_equal(raw[:473],base)
        np.testing.assert_array_equal(y[:473],f['y'])
    assert base.shape==(473,50,129) and raw.shape==(1181,50,129)
    assert y.shape==w.shape==(1181,) and abs(float(w.sum())-473)<1.e-4
    assert np.all(w>0) and np.isfinite(y).all() and np.isfinite(raw).all()
    flat = base.reshape(-1,129)
    mu,sd = flat.mean(0),flat.std(0)+1.e-6
    return tuple(torch.from_numpy(q).float() for q in ((raw-mu)/sd,y>0,w)),mu,sd


def checksum(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def fit(folder,seed,data,stop=STEPS):
    if not 1<=stop<=STEPS:
        raise ValueError('training budget')
    folder = Path(folder)
    folder.mkdir(exist_ok=True,parents=True)
    x,y,w = data
    digest = hashlib.sha256()
    for t in data:
        digest.update(t.contiguous().numpy().tobytes())
    key = [seed,digest.hexdigest()]
    torch.manual_seed(seed)
    layer = Layer('RESID')
    optim = torch.optim.Adam(layer.parameters(),lr=.001,weight_decay=.01)
    records = []
    frozen = None
    for i in range(1,stop+1):
        path = folder/f'{seed}_{i:03d}.pt'
        parent = records[-1]['sha'] if records else ''
        if path.is_file():
            state = torch.load(path,map_location='cpu',weights_only=True)
            if state['key']!=key or state['step']!=i or state['previous']!=parent:
                raise ValueError('broken trajectory')
            layer.load_state_dict(state['params'])
            optim.load_state_dict(state['optimizer'])
            torch.set_rng_state(state['rng'])
        else:
            if i>10 and frozen is None:
                layer.proj.requires_grad_(False)
                with torch.no_grad():
                    frozen = layer.pool(x)
            z = layer(x) if frozen is None else layer(frozen,pooled=True)
            optim.zero_grad()
            err = ((z.sigmoid()-y)**2*w).sum()/w.sum()
            if not torch.isfinite(err):
                raise ArithmeticError('training diverged')
            err.backward()
            optim.step()
            state = dict(key=key,step=i,previous=parent,params=layer.state_dict(),
                         optimizer=optim.state_dict(),rng=torch.get_rng_state(),loss=err.item())
            tmp = path.with_suffix('.tmp')
            torch.save(state,tmp)
            tmp.replace(path)
        records.append(dict(step=i,seed=seed,loss=state['loss'],sha=checksum(path)))
    return records


def resume(folder):
    torch.manual_seed(15)
    data = (torch.randn(16,50,129),torch.rand(16).round(),torch.ones(16))
    fit(folder/'full',42,data,14)
    for step in (4,10,11,14):
        fit(folder/'resume',42,data,step)
    def equal(a,b):
        if torch.is_tensor(a):
            return torch.equal(a,b)
        if isinstance(a,dict):
            return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
        return a==b
    for i in range(1,15):
        a,b = [torch.load(folder/k/f'42_{i:03d}.pt',map_location='cpu',weights_only=True)
               for k in ('full','resume')]
        a.pop('previous')
        b.pop('previous')
        assert equal(a,b)
    return True


@torch.inference_mode()
def predict(folder,records,x):
    assert x.ndim==3 and x.shape[1:]==(50,129) and len(records)==STEPS
    layer = Layer('RESID')
    layer.eval()
    seed = records[0]['seed']
    scores = []
    for i,item in enumerate(records,1):
        path = folder/f'{seed}_{i:03d}.pt'
        assert checksum(path)==item['sha'] and item['step']==i and item['seed']==seed
        state = torch.load(path,map_location='cpu',weights_only=True)
        assert state['step']==i and state['previous']==(records[i-2]['sha'] if i>1 else '')
        layer.load_state_dict(state['params'])
        if i==10:
            fixed = [v.clone() for v in layer.proj.parameters()]
        if i>10:
            assert all(torch.equal(v,a) for v,a in zip(layer.proj.parameters(),fixed))
        scores.append(layer(x).double().sigmoid().numpy())
    p = np.stack(scores,axis=1)
    assert np.isfinite(p).all()
    return p


def windows(c,rule):
    if rule in clock.WINDOWS:
        return clock.windows(c,rule)
    if rule=='AVG':
        return [np.array([],dtype=int) for _ in range(len(c))]
    if rule!='PREFIX':
        raise ValueError('unknown evidence window')
    return [np.flatnonzero((c.active&(c.ready<when)).to_numpy()) for when in c.decision]


def decision(p,y,known,i):
    if (p.shape!=(len(y),300) or not np.isfinite(p[i]).all() or np.any((p[i]<0)|(p[i]>1))
        or not np.isin(y[known],[0.,1.]).all() or (len(known) and (min(known)<0 or max(known)>=i))):
        raise ValueError('invalid evidence')
    if not np.isfinite(p[known]).all():
        raise ValueError('incomplete predictions in window')
    loss = ((p[known]-y[known,None])**2).sum(0)
    raw = np.exp(-2*(loss-loss.min()))
    weight = raw/raw.sum()
    # Center explicitly so a panel of indifferent predictions cannot flip due to rounding.
    total = .5+float(weight@(p[i]-.5))
    return total,weight


def record(probs,y,c,rule,first=0):
    if not c.index.is_monotonic_increasing or not c.index.is_unique:
        raise ValueError('unaligned clock')
    result = []
    for i,known in enumerate(windows(c,rule)):
        if i<first or not c.active.iloc[i]:
            continue
        when = c.decision.iloc[i]
        assert c.active.iloc[known].all() and (c.ready.iloc[known]<when).all()
        z,w = decision(probs,y,known,i)
        blocked = (c.ready>=when).to_numpy()
        invisible = np.where(blocked,np.nan,y)
        px = probs.copy()
        px[i+1:] = np.nan
        z2,w2 = decision(px,invisible,known,i)
        assert z2==z and np.array_equal(w,w2)
        assert abs(w.sum()-1.)<1.e-12
        if not len(known):
            assert (w==1./300.).all()
        weight = w.reshape(3,100)
        details = {}
        for j,s in enumerate(SEEDS):
            v = weight[j]
            details[f'w{s}'] = float(v.sum())
            details[f'step{s}'] = float(v@np.arange(1,101)/v.sum()) if v.sum()>0. else None
        result.append(dict(arm=rule,date=c.index[i],n=len(known),decision=when,
            earliest=c.ready.iloc[known[0]] if len(known) else pd.NaT,
            latest=c.ready.iloc[known[-1]] if len(known) else pd.NaT,probability=z,choose_long=z>.5,
            effective=1./float(w@w),weights=json.dumps(w.tolist(),separators=(',',':'),allow_nan=False),**details))
    frame = pd.DataFrame(result)
    if not frame.empty:
        # AVG has no mature rows by design. Keep that all-NaT column timezone aware
        # before concatenation, otherwise a parquet roundtrip changes its dtype.
        for key in ('earliest','latest'):
            frame[key] = pd.array(frame[key],dtype=c.ready.dtype)
    return frame

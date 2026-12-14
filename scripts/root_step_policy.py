"""Three unselected ROOT trajectories and mature member-level shadow returns."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch

import adaptive_members as clocks
from hybrid_persistent import read,save,sha
import legacy_training_check as trainer
from matched_objectives import Objective

SEEDS = (42,43,44)
COUNT = 100
ARMS = ('FLAT',*clocks.WINDOWS)


def restore(path,record):
    if sha(path)!=record['sha']:
        raise ValueError('step hash mismatch')
    return torch.load(path,weights_only=True,map_location='cpu')


def fit(directory,seed,train,stop=COUNT):
    """Input consists of just training x,y,w. Never select an epoch in this routine."""
    x,y,w = train
    key = [seed,'ROOT',473,*[trainer.signature(v) for v in train]]
    directory.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(seed)
    net = trainer.LegPool()
    opt = torch.optim.Adam(net.parameters(),lr=.001,weight_decay=.01)
    loss_fn = Objective('ROOT')
    trace,pooled,prev = [],None,''
    for step in range(1,stop+1):
        path = directory/f'{seed}_{step:03d}.pt'
        proof = path.with_suffix('.json')
        if proof.is_file():
            rec = read(proof)
            state = restore(path,rec)
            if (state['step']!=step or state['key']!=key or state['previous']!=prev
                    or rec['loss']!=state['loss'] or rec['step']!=step):
                raise ValueError('wrong step, preceding state or training sample')
            net.load_state_dict(state['model'])
            opt.load_state_dict(state['optimizer'])
            torch.set_rng_state(state['rng'])
        else:
            if step>10 and pooled is None:
                net.proj.requires_grad_(False)
                with torch.no_grad():
                    pooled = net.pooled(net.proj(x))
            z = net.readout(pooled) if pooled is not None else net(x)
            loss = (loss_fn(z,y)*w).sum()/473
            opt.zero_grad()
            loss.backward()
            opt.step()
            if not np.isfinite(loss.item()):
                raise ValueError('nonfinite loss')
            trainer.commit(path,dict(step=step,model=net.state_dict(),key=key,loss=loss.item(),previous=prev,
                                     optimizer=opt.state_dict(),rng=torch.get_rng_state()))
            rec = dict(step=step,loss=loss.item(),sha=sha(path))
            save(proof,rec)
        prev = rec['sha']
        trace.append(rec)
    return trace


def self_check(directory):
    torch.manual_seed(85)
    train = (torch.randn(12,50,129),torch.rand(12).round(),torch.ones(12))
    a,b = directory/'whole',directory/'broken'
    full = fit(a,42,train,13)
    for end in (4,10,11,13):
        part = fit(b,42,train,end)
    for x,y in zip(full,part,strict=True):
        assert x['loss']==y['loss']
        name = f"42_{x['step']:03d}.pt"
        one,two = restore(a/name,x),restore(b/name,y)
        for key in ('rng','model','optimizer'):
            def same(v,u):
                if isinstance(v,dict):
                    return v.keys()==u.keys() and all(same(v[i],u[i]) for i in v)
                if isinstance(v,(list,tuple)):
                    return len(v)==len(u) and all(same(k,l) for k,l in zip(v,u))
                return torch.equal(v,u) if torch.is_tensor(v) else v==u
            assert same(one[key],two[key])
    return True


@torch.inference_mode()
def predictions(directory,spec,features):
    net = trainer.LegPool()
    x = (torch.as_tensor(features)-torch.tensor(spec['center']))/torch.tensor(spec['scale'])
    assert x.ndim==3 and tuple(x.shape[1:])==(50,129)
    result = []
    assert len(spec['trace'])==COUNT
    for step,rec in enumerate(spec['trace'],1):
        path = directory/f"{spec['seed']}_{step:03d}.pt"
        assert step==rec['step'] and rec==read(path.with_suffix('.json'))
        net.load_state_dict(restore(path,rec)['model'])
        result.append(net(x).numpy().copy())
    z = np.column_stack(result).astype(float)
    assert np.isfinite(z).all()
    return z


def weights(net,known):
    """Use the midrank of rounded cumulative log returns including half the tie count."""
    n = net.shape[1]
    if len(known)==0:
        return np.full(n,1./n)
    mature = net[known]
    if not np.isfinite(mature).all() or (mature<=-1).any():
        raise ValueError('missing or invalid mature shadow return')
    x = np.round(np.log1p(mature).sum(0),12)
    ordered = np.sort(x)
    rank = (ordered.searchsorted(x,'left')+ordered.searchsorted(x,'right'))/(2.*n)
    w = (.5+rank)/n
    assert abs(w.sum()-1.)<1.e-12 and w.max()/w.min()<3.
    return w


def record(scores,net,clock,arm,start):
    if arm not in ARMS:
        raise ValueError('unknown rolling window')
    windows = ([np.empty(0,dtype=int)]*len(clock) if arm=='FLAT' else clocks.windows(clock,arm))
    rows = []
    ready = pd.DatetimeIndex(clock.ready)
    times = pd.DatetimeIndex(clock.decision)
    for i in np.flatnonzero(clock.active):
        if i<start:
            continue
        known = windows[i]
        w = weights(net,known)
        hidden = net.copy()
        hidden[ready>=times[i]] = np.nan
        again = weights(hidden,known)
        np.testing.assert_array_equal(w,again)
        assert np.isfinite(scores[i]).all() and (ready[known]<times[i]).all()
        value = float(np.dot(w,scores[i]))
        assert np.dot(again,scores[i])==value
        stamp = ready[known]
        detail = {}
        for s,vec in zip(SEEDS,w.reshape(len(SEEDS),COUNT),strict=True):
            detail[f'w{s}'] = float(vec.sum())
            detail[f'step{s}'] = float(vec@np.arange(1,COUNT+1)/vec.sum())
        rows.append(dict(arm=arm,date=clock.index[i],decision=times[i],n=len(known),
                         earliest=stamp.min(),latest=stamp.max(),score=value,main_long=value>0,
                         effective=1./float(w@w),mean_step=float(w.reshape(-1,COUNT).sum(0)@np.arange(1,COUNT+1)),
                         weights=json.dumps(w.tolist(),allow_nan=False,separators=(',',':')),**detail))
    frame = pd.DataFrame(rows)
    for key in ('earliest','latest'):
        frame[key] = pd.to_datetime(frame[key],utc=True).dt.tz_convert('Asia/Shanghai').astype(clock.ready.dtype)
    return frame

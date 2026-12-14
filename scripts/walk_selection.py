"""Checkpoint path with training data only and a separate, timestamped loss selector."""
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

import legacy_training_check as trainer
from matched_objectives import Objective
from hybrid_persistent import read,save,sha

NAMES = ('BCE','ROOT')
SEEDS = (42,43,44)


def loss(name,z,y):
    if name=='BCE':
        return F.binary_cross_entropy_with_logits(z,y,reduction='none')
    if name=='ROOT':
        return Objective('ROOT')(z,y)
    raise ValueError('unknown objective')


def train(folder,name,seed,train,output_features,limit=100):
    """No validation labels, masks or validation losses are available for optimizer steps."""
    x,y,w = train
    key = [seed,name,*[trainer.signature(v) for v in train]]
    folder.mkdir(exist_ok=True,parents=True)
    torch.manual_seed(seed)
    net = trainer.LegPool()
    optimizer = torch.optim.Adam(net.parameters(),lr=.001,weight_decay=.01)
    proof,values,prior,reduced = [],[],'',None
    for t in range(1,limit+1):
        file = folder/f'step{t:03d}.pt'
        meta = file.with_suffix('.json')
        if meta.is_file():
            record = read(meta)
            assert record['sha']==sha(file)
            state = torch.load(file,weights_only=True,map_location='cpu')
            assert state['key']==key and state['previous']==prior and state['epoch']==record['step']==t
            assert state['loss']==record['loss']
            net.load_state_dict(state['model'])
            optimizer.load_state_dict(state['optimizer'])
            torch.set_rng_state(state['rng'])
        else:
            if t>10 and reduced is None:
                net.proj.requires_grad_(False)
                with torch.no_grad():
                    reduced = net.pooled(net.proj(x))
            z = net(x) if reduced is None else net.readout(reduced)
            value = (loss(name,z,y)*w).sum()/473
            assert torch.isfinite(value)
            optimizer.zero_grad()
            value.backward()
            optimizer.step()
            trainer.commit(file,dict(previous=prior,epoch=t,key=key,loss=float(value.item()),
                                     model=net.state_dict(),optimizer=optimizer.state_dict(),rng=torch.get_rng_state()))
            record = dict(step=t,sha=sha(file),loss=float(value.item()))
            save(meta,record)
        with torch.inference_mode():
            values.append(net(output_features).detach().cpu().clone())
        proof.append(record)
        prior = record['sha']
    result = torch.stack(values,dim=1)
    assert torch.isfinite(result).all()
    return proof,result


def choose(name,rows,labels):
    if rows.ndim!=2 or rows.shape[1]!=100 or len(rows)!=len(labels):
        raise ValueError('incorrect step-loss matrix')
    if len(rows)==0:
        return 0
    if not np.isfinite(rows).all() or not np.isin(labels,[0.,1.]).all():
        raise ValueError('missing confirmed observations')
    v = torch.as_tensor(np.ascontiguousarray(rows.T),dtype=torch.float32)
    y = torch.as_tensor(labels,dtype=torch.float32).view(1,-1).expand_as(v)
    risk = loss(name,v,y).mean(1)
    return int(torch.argmin(risk).item())+1


def path(name,raw,calendar,y,first_history):
    """Only mature, complete examples enter selection; do not drop any trade date."""
    when,ready = (pd.DatetimeIndex(calendar[k]) for k in ('decision','ready'))
    if (not when.is_monotonic_increasing or not when.is_unique or not ready.is_monotonic_increasing
        or not (when<ready).all() or first_history<=when[-1] or len(when)!=len(y)):
        raise ValueError('bad maturity calendar')
    if raw.shape!=(len(when),100) or not np.isfinite(raw).all():
        raise ValueError('expected every prediction, including unlabeled weeks')
    data = []
    for j,now in enumerate([*when,first_history]):
        # These rows have passed the full two-week embargo. Only now is eligibility checked.
        limit = int(ready.searchsorted(now,side='left'))
        assert limit<=j
        known = np.flatnonzero(np.isfinite(y[:limit]))
        step = choose(name,raw[known],y[known])
        future = ready>=now
        hidden_y,hidden_x = np.array(y,copy=True,dtype=float),raw.copy()
        hidden_y[future] = np.nan
        hidden_x[future] = np.nan
        observed = np.flatnonzero(np.isfinite(hidden_y))
        np.testing.assert_array_equal(observed,known)
        assert step==choose(name,hidden_x[observed],hidden_y[observed])
        score = None
        if j<len(when):
            score = float(raw[j,step-1]) if step else float(raw[j].mean(dtype=np.float64))
            prefix = raw[:j+1].copy()
            assert score==(float(prefix[-1,step-1]) if step else float(prefix[-1].mean(dtype=np.float64)))
        cutoff = ready[known[-1]].isoformat() if len(known) else ''
        data.append(dict(known=len(known),through=cutoff,step=step,score=score))
    return data

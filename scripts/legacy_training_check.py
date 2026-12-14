"""Hold augmentation bundles, seeds and validation selection fixed when breaking label alignment."""
from copy import deepcopy
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def bundles(years,enabled,origins,variants):
    n = len(years)
    enabled = np.asarray(enabled,bool)
    a = np.flatnonzero(enabled)
    np.testing.assert_array_equal(origins,np.repeat(a,3))
    np.testing.assert_array_equal(variants,np.tile(np.arange(3),len(a)))
    labels = np.column_stack([np.asarray(years),enabled])
    groups = [np.flatnonzero((labels==k).all(1)) for k in np.unique(labels,axis=0)]
    rows = np.full((n,3),-1)
    rows[a] = n+np.arange(len(a)*3).reshape(-1,3)
    return groups,rows


def mapping(index,groups,rows):
    if index<0:
        raise ValueError('negative permutation')
    n = len(rows)
    p = np.arange(n)
    if index:
        rng = np.random.default_rng(2026121400+index)
        for g in groups:
            p[g] = rng.permutation(g)
    enabled = rows[:,0]>=0
    order = np.r_[p,rows[p[enabled]].ravel()]
    np.testing.assert_array_equal(np.sort(order),np.arange(n+3*enabled.sum()))
    return order


def specs():
    return ([('actual',0,0)]+[('shuffled',i,0) for i in range(1,200)]+
            [('fresh',0,i) for i in range(1,40)]+[('paired',i,i) for i in range(1,40)])


def seed_for(init,encoder):
    assert encoder in (42,43,44)
    return encoder if init==0 else 120000+3*init+encoder-42


def signature(tensor):
    return hashlib.sha256(tensor.contiguous().cpu().numpy().tobytes()).hexdigest()


class LegPool(nn.Module):
    """Keep initialization order and per-stock projection order identical to the original."""
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(129,32)
        self.norm = nn.LayerNorm(32)
        self.ffn = nn.Sequential(nn.Linear(32,64),nn.GELU(),nn.Linear(64,32))
        self.final_norm = nn.LayerNorm(32)
        self.output = nn.Linear(64,1)

    def pooled(self,x):
        return torch.stack((x[:,:40].mean(1),x[:,40:].mean(1)),dim=1)

    def readout(self,x):
        p = self.norm(x)
        return self.output(self.final_norm(p+self.ffn(p)).flatten(1)).flatten()

    def forward(self,x):
        return self.readout(self.pooled(self.proj(x)))


def commit(path,state):
    tmp = path.with_suffix('.writing')
    torch.save(state,tmp)
    tmp.replace(path)


def train(tensors,seed,path,stop=100,*,divisor=None,mask=None,objective=None):
    """Complete checkpoint after every full-batch optimizer update."""
    x,y,w,vx,vy = tensors
    nval = len(vx) if mask is None else len(mask)
    if not (0<stop<=100 and x.ndim==3 and len(w)==len(x)==len(y) and nval==len(vy)):
        raise ValueError('invalid budget or data')
    key = [seed,signature(y),signature(vy),signature(w)]
    if divisor is not None or mask is not None:
        key.extend([divisor,signature(mask) if mask is not None else None])
    if objective is None:
        def loss_vector(z,target):
            return F.binary_cross_entropy_with_logits(z,target,reduction='none')
    else:
        key.append([objective.name,signature(x),signature(vx)])
        loss_vector = objective
    denom = w.sum() if divisor is None else divisor
    torch.manual_seed(seed)
    net = LegPool()
    opt = torch.optim.Adam(net.parameters(),lr=.001,weight_decay=.01)
    if path.is_file():
        state = torch.load(path,map_location='cpu',weights_only=True)
        if state['key']!=key or state['epoch']!=len(state['trace']) or state['epoch']>stop:
            raise ValueError('recovery key mismatch')
        if state['epoch']==stop:
            return state
        net.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        torch.set_rng_state(state['rng'])
    else:
        state = dict(key=key,epoch=0,best=float('inf'),step=0,trace=[],initial=deepcopy(net.state_dict()))
    reduced = None
    for epoch in range(state['epoch']+1,stop+1):
        if epoch>10 and reduced is None:
            net.proj.requires_grad_(False)
            with torch.no_grad():
                reduced = net.pooled(net.proj(x))
        z = net.readout(reduced) if reduced is not None else net(x)
        loss = (loss_vector(z,y)*w).sum()/denom
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            logits = net(vx)
            val = float(loss_vector(logits if mask is None else logits[mask],vy).mean())
        assert np.isfinite([loss.item(),val]).all()
        state['trace'].append([loss.item(),val])
        if val<state['best']:
            state.update(best=val,step=epoch,selected=deepcopy(net.state_dict()))
        if epoch==10:
            state['early'] = deepcopy(net.state_dict())
        state.update(epoch=epoch,model=net.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state())
        commit(path,state)
    return state


def predict(state,features):
    net = LegPool()
    with torch.inference_mode():
        signals = []
        for slot in ('selected','initial','early','model'):
            net.load_state_dict(state[slot])
            signals.append(net(features).numpy())
    return np.stack(signals)


def resume_check(root):
    torch.manual_seed(36)
    x = torch.randn(16,50,129)
    y = torch.rand(16).round()
    settings = x,y,torch.ones(16),x[:5],y[:5]
    straight = train(settings,42,Path(root)/'whole.pt',13)
    file = Path(root)/'broken.pt'
    for epoch in (3,10,11,13):
        if file.is_file() and torch.load(file,map_location='cpu',weights_only=True)['epoch']>epoch:
            continue
        resumed = train(settings,42,file,epoch)
    def equal(a,b):
        if isinstance(a,dict):
            return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
        if torch.is_tensor(a):
            return torch.equal(a,b)
        return a==b
    assert equal(straight,resumed) and equal(resumed,train(settings,42,file,13))
    return True

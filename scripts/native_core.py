"""Shared stock layers, action set and resumable training. No external predictions."""
from pathlib import Path
import math
import os
import random
import tempfile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


SEEDS = (42,43,44)
WIDTH = 64
WINDOW = 40
LONG, SHORT = 20,10


def deterministic(seed,device):
    if str(device).startswith('cuda'):
        assert os.environ['CUBLAS_WORKSPACE_CONFIG']==':4096:8' and torch.cuda.is_available()
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class Pool:
    """Inputs only. Prices after a decision and observed fills have no path here."""
    def __init__(self,path,device):
        with np.load(path,allow_pickle=False) as a:
            self.names = a['names']
            self.dates = a['dates']
            self.x = torch.tensor(np.concatenate((a['x'],a['valid'][...,None]),axis=2),device=device)
            for k in ('eligible_long','eligible_short','context'):
                setattr(self,k,torch.as_tensor(a[k],device=device))
        assert self.x.dtype==torch.float32 and self.x.size(2)==31
        assert np.all(self.names[:-1]<self.names[1:]) and np.all(self.dates[:-1]<self.dates[1:])
        assert torch.isfinite(self.x).all() and torch.isfinite(self.context).all()
        assert not (self.eligible_short&~self.eligible_long).any()
        self.view = self.x.unfold(0,WINDOW,1).transpose(-2,-1)

    def window(self,t):
        # A single gathered batch materializes only the requested trailing windows.
        if not torch.all((t>=WINDOW-1)&(t<len(self.dates))):
            raise ValueError('invalid original calendar row')
        return self.view[t-WINDOW+1]

    def decision(self,t):
        return self.window(t),self.context[t],self.eligible_long[t],self.eligible_short[t]


class Stocks(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch = nn.Sequential(nn.Linear(4*31,24),nn.GELU())
        self.mix = nn.Linear(24*10+31,WIDTH)
        self.ff = nn.Sequential(nn.LayerNorm(WIDTH),nn.Linear(WIDTH,2*WIDTH),nn.GELU(),
                                nn.Linear(2*WIDTH,WIDTH))
        self.norm = nn.LayerNorm(WIDTH)
        self.predict = nn.Linear(WIDTH,2)

    def forward(self,x):
        b,n,t,k = x.shape
        if (t,k)!=(WINDOW,31):
            raise ValueError('need 40 consecutive weeks by 31 fields')
        patches = self.patch(x.reshape(b,n,10,4*31)).flatten(2)
        hidden = self.mix(torch.cat((patches,x[:,:,-1]),dim=-1))
        stock = self.norm(hidden+self.ff(hidden))
        score,rise = self.predict(stock).unbind(-1)
        return stock,score,rise


def choose(score,long_ok,short_ok):
    if not (long_ok.shape==short_ok.shape==score.shape and score.ndim==2 and
            long_ok.dtype==short_ok.dtype==torch.bool and torch.isfinite(score).all()):
        raise ValueError('misaligned stock decision')
    if (short_ok&~long_ok).any() or (long_ok.sum(1)<LONG+SHORT).any() or (short_ok.sum(1)<SHORT).any():
        raise ValueError('inactive week or insufficient eligible names')
    def first(order,mask,n):
        return torch.argsort(order.masked_fill(~mask,torch.inf),dim=1,stable=True)[:,:n]
    buy = first(-score,long_ok,LONG)
    free = short_ok.scatter(1,buy,False)
    reserve = first(score,short_ok,SHORT)
    sell = first(score,free,SHORT)
    tight = free.sum(1,keepdim=True)<SHORT
    sell = torch.where(tight,reserve,sell)
    alt = first(-score,long_ok.scatter(1,reserve,False),LONG)
    return torch.cat((torch.where(tight,alt,buy),sell),1)


def gather(x,ids):
    return x.gather(1,ids.unsqueeze(-1).expand(-1,-1,x.shape[-1])) if x.ndim==3 else x.gather(1,ids)


def stock_loss(score,rise,ret,mask):
    n = mask.sum(1,keepdim=True)
    if (n==0).any():
        raise ValueError('empty training date')
    raw = torch.where(mask,ret,0.)
    center = raw.sum(1,keepdim=True)/n
    diff = torch.where(mask,raw-center,0.)
    std = (diff.square().sum(1,keepdim=True)/n).sqrt()+.001
    target = (diff/std).clamp(-3.,3.)
    fit = F.smooth_l1_loss(score,target,reduction='none')
    up = F.binary_cross_entropy_with_logits(rise,(raw>0.).float(),reduction='none')
    return ((fit+.25*up)*mask).sum(1)/n[:,0]


def train_step(net,opt,loss):
    opt.zero_grad(set_to_none=True)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    return norm.detach()


def atomic_save(state,path):
    path.parent.mkdir(exist_ok=True,parents=True)
    temp = path.with_suffix('.partial')
    with temp.open('wb') as f:
        torch.save(state,f)
        f.flush()
        os.fsync(f.fileno())
    temp.replace(path)


def checkpoint(path,net,opt,meta,history):
    atomic_save(dict(meta=meta,model=net.state_dict(),optim=opt.state_dict(),epoch=len(history),
                     history=history,cpu=torch.get_rng_state(),py=random.getstate(),
                     numpy=_np_state(),gpu=torch.cuda.get_rng_state() if next(net.parameters()).is_cuda else None),path)


def _np_state():
    name,arr,*tail = np.random.get_state()
    return (name,arr.tolist(),*tail)


def resume(path,net,opt,meta):
    if not path.is_file():
        return []
    state = torch.load(path,map_location='cpu',weights_only=True)
    if state['meta']!=meta or len(state['history'])!=state['epoch']:
        raise ValueError('state belongs to a different run')
    net.load_state_dict(state['model'])
    opt.load_state_dict(state['optim'])
    random.setstate(state['py'])
    name,arr,*tail = state['numpy']
    np.random.set_state((name,np.asarray(arr,dtype=np.uint32),*tail))
    torch.set_rng_state(state['cpu'])
    if next(net.parameters()).is_cuda:
        torch.cuda.set_rng_state(state['gpu'])
    else:
        assert state['gpu'] is None
    return state['history']


def restored_pair(factory,step,device,seed,tag):
    """Run one update, commit, then compare a second update with and without a restart."""
    deterministic(seed,device)
    net,opt = factory()
    a = step(net,opt)
    assert math.isfinite(a)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder)/'training_state.pt'
        checkpoint(path,net,opt,tag,[a])
        b = step(net,opt)
        net2,opt2 = factory()
        assert resume(path,net2,opt2,tag)==[a]
        b2 = step(net2,opt2)
        assert b==b2 and math.isfinite(b)
        for key,value in net.state_dict().items():
            torch.testing.assert_close(value,net2.state_dict()[key],atol=0.,rtol=0.)
        for p,q in zip(net.parameters(),net2.parameters(),strict=True):
            for key,value in opt.state[p].items():
                torch.testing.assert_close(value,opt2.state[q][key],atol=0.,rtol=0.,check_device=False)
    return dict(first=a,second=b,recovered=b2,parameters=sum(p.numel() for p in net.parameters()))

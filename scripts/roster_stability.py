"""Measure input-list sensitivity independently of realized returns and transaction prices."""
import numpy as np
import torch

from brier_readout import Layer

ARMS = ('SHARE','MOVE','LIMIT','MAJ')


def allocation(votes,direction,active=None):
    q = np.asarray(votes,dtype=float)
    d = np.asarray(direction,dtype=float)
    a = np.ones_like(q,dtype=bool) if active is None else np.asarray(active,dtype=bool)
    if q.ndim!=1 or d.shape!=q.shape or q.shape!=a.shape:
        raise ValueError('shape mismatch')
    if not ((q>=0)&(q<=1)).all() or not ((d==0)|(d==1)).all():
        raise ValueError('invalid direction')
    move = np.zeros_like(q)
    last = None
    for j,(x,y,on) in enumerate(zip(q,d,a)):
        if not on:
            last = None
            continue
        last = x if last is None else min(max(last,min(x,y)),max(x,y))
        move[j] = last
    cap = np.minimum(.25,abs(q-d))
    result = dict(SHARE=q,MOVE=move,LIMIT=np.where(d==1.,1.-cap,cap),MAJ=(q>.5).astype(float))
    return {k:np.where(a,v,0.) for k,v in result.items()}


def network(spec):
    if spec['arm']!='RESID' or spec['objective']!='SQUARE':
        raise ValueError('requires fresh class margin weights')
    net = Layer('RESID')
    net.load_state_dict({k:torch.tensor(v,dtype=torch.float32) for k,v in spec['params'].items()})
    return net.double().eval()


def standardized(spec,x):
    if x.ndim!=3 or x.shape[1:]!=(50,129) or not torch.isfinite(x).all():
        raise ValueError('expected weekly 50 by 129 inputs')
    if not ((x[:,:40,-1]==1).all() and (x[:,40:,-1]==-1).all()):
        raise ValueError('invalid side marker')
    return (x.double()-torch.tensor(spec['center'],dtype=torch.float64))/torch.tensor(spec['scale'],dtype=torch.float64)


@torch.inference_mode()
def enumerate_scores(spec,x):
    net = network(spec)
    projected = net.proj(standardized(spec,x))
    def terms(panel,side):
        # The original head acts on both mean vectors separately, up to the final affine sum.
        leave = (panel.sum(1,keepdim=True)-panel)/(panel.shape[1]-1)
        return net.factors(leave)@net.output.weight.view(2,32)[side]
    a,b = projected[:,:40],projected[:,40:]
    full = net(torch.stack((a.mean(1),b.mean(1)),dim=1),pooled=True)
    deleted = terms(a,0)[:,:,None]+terms(b,1)[:,None,:]+net.output.bias.item()
    assert deleted.shape==(len(x),40,10)
    return full.numpy(),deleted.numpy()


@torch.inference_mode()
def naive(spec,x):
    """One independent full recomputation for every possible pair of removals."""
    net = network(spec)
    z = standardized(spec,x)
    a = torch.stack([z[:,[k for k in range(40) if k!=i]].mean(1) for i in range(40)],1)
    b = torch.stack([z[:,[k for k in range(40,50) if k!=i]].mean(1) for i in range(40,50)],1)
    pairs = torch.stack((a[:,:,None].expand(-1,-1,10,-1),b[:,None].expand(-1,40,-1,-1)),3)
    v = net(net.proj(pairs.reshape(-1,2,129)),pooled=True)
    return net(z).numpy(),v.reshape(len(x),40,10).numpy()


def combine(by_head):
    if set(by_head)!={42,43,44}:
        raise ValueError('missing encoder score')
    original,deleted = [np.stack([by_head[s][j] for s in (42,43,44)]).mean(0) for j in range(2)]
    if not np.isfinite(original).all() or not np.isfinite(deleted).all():
        raise ValueError('nonfinite score')
    votes = deleted>0
    q = votes.mean((1,2))
    return dict(score=original,choose_long=(original>0),support=q,
        low=deleted.min((1,2)),high=deleted.max((1,2)),spread=deleted.std((1,2)),
        flips=(votes!=(original>0)[:,None,None]).sum((1,2)),
        smallest=np.abs(deleted).min((1,2)),
        delete_long=[','.join(map(str,row)) for row in votes.sum(2)],
        delete_short=[','.join(map(str,row)) for row in votes.sum(1)],
        outcomes=[np.packbits(row).tobytes().hex() for row in votes],
        scores=[','.join(map(str,row.ravel().tolist())) for row in deleted])

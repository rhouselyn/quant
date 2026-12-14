from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import native_core as core
import run_native_rank as warm


def test_ties_and_reserved_short_stock_set():
    score = torch.zeros(2,60)
    allowed = torch.ones(2,60,dtype=torch.bool)
    short = allowed.clone()
    short[0,10:] = False
    ids = core.choose(score,allowed,short)
    assert torch.equal(ids[0,:20],torch.arange(10,30))
    assert torch.equal(ids[0,20:],torch.arange(10))
    assert torch.equal(ids[1],torch.arange(30))
    short[0,0] = False
    with pytest.raises(ValueError):
        core.choose(score,allowed,short)


def test_ineligible_stock_cannot_be_chosen():
    s = torch.arange(52).float()[None,:]
    long_ok = (s>0)&(s<51)
    ids = core.choose(s,long_ok,(s>=7)&long_ok)
    assert ids.tolist()==[list(range(50,30,-1))+list(range(7,17))]


def test_loss_does_not_consume_unknown_labels():
    mask = torch.tensor([[True,False,True]])
    r = torch.tensor([[-.1,torch.nan,.2]])
    s = torch.tensor([[.2,1.,.3]])
    l = core.stock_loss(s,s,r,mask)
    r[~mask] = 42.
    assert torch.equal(l,core.stock_loss(s,s,r,mask)) and torch.isfinite(l).all()


def test_strict_trailing_windows(tmp_path):
    v = np.random.default_rng(2)
    shape = (60,40)
    data = dict(x=v.normal(size=shape+(30,)).astype('f'),dates=np.arange(60),names=np.arange(40),
               eligible_long=np.ones(shape,bool),eligible_short=np.ones(shape,bool),valid=np.ones(shape,bool),
               context=np.zeros((60,6),'f'))
    np.savez(tmp_path/'x.npz',**data)
    pool = core.Pool(tmp_path/'x.npz','cpu')
    t = torch.tensor([45,46])
    w = pool.window(t)
    assert torch.equal(w[1],pool.x[7:47].transpose(0,1))
    pool.x[47:] *= 17
    assert torch.equal(w,pool.window(t))
    with pytest.raises(ValueError):
        pool.window(torch.tensor([38]))


def test_stock_optimizer_resume():
    torch.set_num_threads(2)
    def step(net,opt):
        x = torch.randn(2,40,40,31)
        _,s,r = net(x)
        loss = core.stock_loss(s,r,torch.randn_like(s),torch.ones_like(s).bool()).mean()
        core.train_step(net,opt,loss)
        return float(loss.detach())
    for seed in core.SEEDS:
        core.restored_pair(lambda:warm.model('cpu'),step,'cpu',seed,dict(seed=seed))

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import native_tokens as joint


def fake(n=8,m=70):
    torch.set_num_threads(2)
    torch.manual_seed(444)
    x = torch.randn(n,m,40,31)
    ctx = torch.randn(n,6)
    can = torch.ones(n,m,dtype=torch.bool)
    shorts = torch.rand(n,m)>.38
    labels = dict(asset=torch.randn(n,2,m,dtype=torch.double)*.08,
                  fill=torch.rand(n,2,m)>.15,days=torch.arange(n)+4)
    return (x,ctx,can,shorts),labels


def test_decision_cannot_consume_future_or_rejected_names():
    data,labels = fake()
    net,_ = joint.create('ALT',42,'cpu')
    pred = net(*data)
    ids = pred['ids']
    assert torch.all(data[2].gather(1,ids)) and torch.all(data[3].gather(1,ids[:,20:]))
    original = joint.outcomes(ids,labels)
    mask = torch.ones_like(labels['fill'])
    mask[:,0].scatter_(1,ids[:,:20],False)
    mask[:,1].scatter_(1,ids[:,20:],False)
    labels['asset'][mask] = 4000.
    labels['fill'][mask] = ~labels['fill'][mask]
    repeat = joint.outcomes(ids,labels)
    assert all(torch.equal(original[k],repeat[k]) for k in original)
    labels['asset'] *= -1.
    assert torch.equal(net(*data)['target'],pred['target'])
    data[0][-1] *= 4.
    assert torch.equal(net(*data)['target'][:-1],pred['target'][:-1])


def test_identical_initialization_but_distinct_token_exchange():
    data,labels = fake()
    nets = [joint.create(k,42,'cpu')[0] for k in joint.ARMS]
    z = [m(*data) for m in nets]
    for j,model in enumerate(nets):
        assert all(torch.equal(p,q) for p,q in zip(model.parameters(),nets[0].parameters(),strict=True))
        assert torch.equal(z[0]['ids'],z[j]['ids'])
        assert torch.equal(z[j]['target'],z[j%3]['target'])
        assert torch.allclose(z[j]['target'].sum(1),torch.ones(len(data[1])))
        assert torch.allclose(z[j]['unit'][:,:20].sum(1),torch.ones(len(data[1])))
        assert torch.allclose(z[j]['unit'][:,20:].sum(1),torch.ones(len(data[1])))
        assert z[j]['unit'][:,:20].min()>=.025 and z[j]['unit'][:,:20].max()<=.075
        assert z[j]['unit'][:,20:].min()>=.05 and z[j]['unit'][:,20:].max()<=.15
        assert torch.allclose(z[j]['cross'].sum(-1),torch.ones(len(data[1]),4))
    assert torch.equal(z[2]['tasks'][0],torch.eye(4))
    assert z[0]['tasks'].min()>0
    for i,j in ((0,1),(1,2),(2,0)):
        assert (z[i]['target']-z[j]['target']).abs().max()>1.e-5


@pytest.mark.parametrize('arm',joint.ARMS)
def test_all_losses_reach_own_task_and_joint_stock_layers(arm):
    data,settled = fake()
    net,opt = joint.create(arm,43,'cpu')
    out = net(*data)
    terms,_,_ = joint.objective(out,joint.outcomes(out['ids'],settled))
    for value,head in zip(terms,(net.d,net.u,net.risk,net.p),strict=True):
        variables = [head.weight]+([] if arm.startswith('L') else [net.stocks.patch[0].weight])
        for g in torch.autograd.grad(value,variables,retain_graph=True):
            assert torch.isfinite(g).all() and g.abs().sum()>0.
    joint.stock.train_step(net,opt,terms.sum())
    assert (net.stocks.predict.weight.grad is None)==arm.startswith('L')


def test_strict_maturity_purges_equality_and_inactive_rows():
    decision = np.arange(7)
    ready = np.arange(7)+2
    active = decision>=1
    assert list(np.where(joint.mature(ready,decision,active,5))[0])==[1,2]
    with pytest.raises(ValueError):
        joint.mature(ready[::-1],decision,active,5)


def test_cost_path_matches_independent_dense_allocation_with_crossed_sides():
    x,y = fake(n=12)
    pred = joint.create('ALT',44,'cpu')[0](*x)
    ids = pred['ids']
    ids[1] = ids[0].roll(1)
    y['asset'][0,0,ids[0,2]] = float('nan')
    y['fill'][0,0,ids[0,3]] = False
    y['asset'][0,0,ids[0,3]] = 500.
    realized = joint.outcomes(ids,y)
    assert not realized['known'][0,2] and realized['asset'][0,3]==0
    target = torch.zeros_like(y['asset'])
    for row,(pick,weight) in enumerate(zip(ids,pred['target'].detach(),strict=True)):
        target[row,0,pick[:20]] = weight[:20].double()
        target[row,1,pick[20:]] = weight[20:].double()
    ret = torch.nan_to_num(y['asset'])
    mask = (target>0)
    for row in range(len(ids)):
        long = (((ret[row,0]-.001)*y['fill'][row,0])[mask[row,0]]).mean()
        short = (((-ret[row,1]-.001-.0835*int(y['days'][row])/365)*y['fill'][row,1])[mask[row,1]]).mean()
        torch.testing.assert_close(realized['legs'][row],torch.stack((long,short)),atol=1.e-14,rtol=0.)
    for bps,rate in ((10,.0835),(30,.12)):
        net,turn = joint.net_path(ids,pred['target'],realized,bps,rate)
        prev = torch.zeros_like(target[0])
        for i,(h,r) in enumerate(zip(target*y['fill'],ret,strict=True)):
            gross = (h[0]*r[0]-h[1]*r[1]).sum()
            traded = (h-prev).abs().sum()
            value = gross-h[1].sum()*rate*y['days'][i]/365-traded*bps/10000
            prev = h*(1.+r)/(1.+value)
            assert abs(float(value-net[i]))<1.e-12 and abs(float(traded-turn[i]))<1.e-12


def test_task_checkpoint_cpu():
    x,y = fake()
    def step(net,opt):
        pred = net(*x)
        loss = joint.objective(pred,joint.outcomes(pred['ids'],y))[0].sum()
        joint.stock.train_step(net,opt,loss)
        return float(loss.detach())
    for mode in joint.ARMS:
        joint.stock.restored_pair(lambda:joint.create(mode,42,'cpu'),step,'cpu',42,mode)

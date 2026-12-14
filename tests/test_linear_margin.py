import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import linear_margin as m


def test_resume_and_gradients(tmp_path):
    torch.set_num_threads(1)
    assert m.resume(tmp_path)<2.e-8


def test_tangent_exact_at_center_and_additive():
    torch.manual_seed(7)
    net = m.Layer('RESID')
    x = torch.randn(12,50,129)
    x[:,:40,-1],x[:,40:,-1] = 1.,-1.
    mu,sd = torch.randn(129),.1+torch.rand(129)
    linear = m.tangent(net.state_dict(),x.numpy(),mu,sd)
    center = np.repeat(linear['center'],[40,10],axis=0)
    a = np.column_stack((center,x[0,:,-1].numpy()))[None]
    with torch.no_grad():
        real = net.double()((torch.from_numpy(a)-mu)/sd).item()/2.
    pred,values = m.line(linear,a)
    assert abs(pred[0]-real)<1.e-11 and np.max(abs(values))<1.e-14
    a[:,18,39] += .3
    z,terms = m.line(linear,a)
    assert np.isclose(z[0]-pred[0],linear['slope'][0][39]*.3/40)
    assert (terms!=0.).sum()==1
    a[:,0,-1] = -1.
    with pytest.raises(ValueError):
        m.line(linear,a)


def test_zero_derivatives_equal_and_large_derivatives_differ():
    def gradients(fun,x):
        v = torch.tensor(x,dtype=torch.float64,requires_grad=True)
        g, = torch.autograd.grad(fun(v),v,create_graph=True)
        h, = torch.autograd.grad(g,v)
        return g.item(),h.item()
    log = lambda z: torch.logaddexp(-z,torch.zeros_like(z))
    cost = lambda z:(z-2.)**2/8.
    assert gradients(cost,0.)==gradients(log,0.)
    assert gradients(cost,2.)!=gradients(log,2.)

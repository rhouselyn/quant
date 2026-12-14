from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from legacy_training_check import train
from matched_objectives import ARMS,Objective,self_check


def test_analytic_target_and_resume(tmp_path):
    torch.set_num_threads(1)
    assert all(c['resume'] for c in self_check(tmp_path).values())
    prob = torch.linspace(.1,.9,11,dtype=torch.float64)
    means = 2*prob-1
    optimum = {'SQUARE':2*means,'ROOT':2*means/torch.sqrt(1-means**2),'PROB':torch.logit(prob)}
    for k in ARMS:
        fn = Objective(k)
        z = optimum[k].requires_grad_(True)
        loss = fn(z,torch.ones_like(prob))*prob+fn(z,torch.zeros_like(prob))*(1-prob)
        grad, = torch.autograd.grad(loss.sum(),z)
        assert float(grad.abs().max())<1.e-12
    with pytest.raises(ValueError):
        Objective('unknown')


def test_different_objective_or_changed_inputs_cannot_resume(tmp_path):
    torch.set_num_threads(1)
    x = torch.randn(7,50,129)
    y = torch.rand(7).round()
    data = x,y,torch.ones(7),x[:2],y[:2]
    train(data,42,tmp_path/'x.pt',1,objective=Objective('ROOT'))
    with pytest.raises(ValueError):
        train(data,42,tmp_path/'x.pt',2,objective=Objective('PROB'))
    x[0,0,3] += .05
    with pytest.raises(ValueError):
        train(data,42,tmp_path/'x.pt',2,objective=Objective('ROOT'))

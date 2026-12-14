"""Three direction objectives, independent of the old network and decision outputs."""
from dataclasses import dataclass

import torch

from legacy_training_check import train


ARMS = ('SQUARE','ROOT','PROB')


@dataclass(frozen=True)
class Objective:
    name: str

    def __post_init__(self):
        if self.name not in ARMS:
            raise ValueError('unregistered objective')

    def __call__(self,z,y):
        t = 2*y-1.
        if self.name=='SQUARE':
            return (z*.5-t).square()*.5
        if self.name=='ROOT':
            return (torch.sqrt(4+z.square())-z*t)*.5
        return (z.sigmoid()-y).square()

    def expected_gradient(self,z,y):
        t = 2*y-1.
        if self.name=='SQUARE':
            return (z*.5-t)*.5
        if self.name=='ROOT':
            return (z/torch.sqrt(4+z.square())-t)*.5
        p = z.sigmoid()
        return 2*(p-y)*p*(1.-p)


def self_check(folder):
    torch.manual_seed(117)
    x = torch.randn(17,50,129)
    y = torch.rand(17).round()
    mask = torch.tensor([0,2,4,5])
    toy = x,y,torch.ones_like(y),x[:6],y[mask]
    checks = {}
    for name in ARMS:
        fn = Objective(name)
        z = torch.linspace(-40.,40.,81,dtype=torch.float64,requires_grad=True)
        labels = torch.arange(len(z))%2
        grad, = torch.autograd.grad(fn(z,labels).sum(),z)
        err = float((grad-fn.expected_gradient(z,labels).detach()).abs().max())
        assert err<1.e-14
        config = dict(divisor=17,mask=mask,objective=fn)
        a = train(toy,42,folder/(name+'_full.pt'),13,**config)
        part = folder/(name+'_resume.pt')
        for step in (3,10,11,13):
            if part.is_file() and torch.load(part,weights_only=True,map_location='cpu')['epoch']>step:
                continue
            b = train(toy,42,part,step,**config)
        assert a['trace']==b['trace'] and a['step']==b['step']
        for which in ('initial','early','selected','model'):
            assert all(torch.equal(v,b[which][k]) for k,v in a[which].items())
        checks[name] = dict(gradient=err,resume=True)
    return checks

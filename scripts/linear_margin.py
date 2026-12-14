"""Quadratic signed-margin forecasts and an exact, data-only affine tangent export."""
from copy import deepcopy
import hashlib

import numpy as np
import torch

from brier_readout import Layer,validate

ARMS = ('LINE','CURVE')


def fit(tensors,seed,path,stop=100):
    validate(*tensors)
    if not 1<=stop<=100:
        raise ValueError('invalid step')
    x,y,w,v,vy = tensors
    t,vt = y*2-1,vy*2-1
    key = hashlib.sha256()
    for a in tensors:
        key.update(a.contiguous().numpy().tobytes())
    torch.manual_seed(seed)
    model = Layer('RESID')
    opt = torch.optim.Adam(model.parameters(),lr=.001,weight_decay=.01)
    cp = dict(seed=seed,data=key.hexdigest(),step=0,trace=[],loss=float('inf'),selected=0)
    if path.is_file():
        cp = torch.load(path,weights_only=True,map_location='cpu')
        if cp['seed']!=seed or cp['data']!=key.hexdigest() or cp['step']!=len(cp['trace']) or cp['step']>stop:
            raise ValueError('mismatched checkpoint')
        model.load_state_dict(cp['model'])
        opt.load_state_dict(cp['optimizer'])
        torch.set_rng_state(cp['rng'])
    cached = None
    for i in range(cp['step']+1,stop+1):
        if i>10 and cached is None:
            model.proj.requires_grad_(False)
            with torch.no_grad():
                cached = model.pool(x)
        z = model(x) if cached is None else model(cached,pooled=True)
        cost = .5*(w*(z/2.-t).square()).sum()/w.sum()
        opt.zero_grad()
        cost.backward()
        opt.step()
        with torch.no_grad():
            validation = float(.5*(model(v)/2.-vt).square().mean())
        if not np.isfinite([cost.item(),validation]).all():
            raise ArithmeticError('nonfinite losses')
        if validation<cp['loss']:
            cp.update(selected=i,loss=validation,winner=deepcopy(model.state_dict()))
        if i==10:
            cp['locked'] = deepcopy(model.proj.state_dict())
        cp['trace'].append([cost.item(),validation])
        cp.update(step=i,model=model.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state())
        tmp = path.with_suffix('.tmp')
        torch.save(cp,tmp)
        tmp.replace(path)
    assert cp['selected']==1+int(np.argmin(np.asarray(cp['trace'])[:,1]))
    if stop>=10:
        assert all(torch.equal(v,cp['model']['proj.'+k]) for k,v in cp['locked'].items())
    return cp


def tangent(params,base,mu,sd):
    """Exactly the first derivative of the two-leg margin at the unaugmented training center."""
    net = Layer('RESID')
    net.load_state_dict(params)
    net.double().eval().requires_grad_(False)
    if base.ndim!=3 or base.shape[1:]!=(50,129):
        raise ValueError('need the original training roster')
    targets = np.stack([base[:,:40,:128].mean((0,1),dtype=float),base[:,40:,:128].mean((0,1),dtype=float)])
    center = torch.tensor(targets,dtype=torch.float64,requires_grad=True)
    flags = torch.tensor([[1.],[-1.]],dtype=torch.float64)

    def value(coord):
        means = torch.cat([coord,flags.expand(len(coord),2,1)],dim=2)
        p = net.proj((means-mu.double())/sd.double())
        return net(p,pooled=True)/2.

    margin = value(center[None])[0]
    beta, = torch.autograd.grad(margin,center)
    with torch.no_grad():
        h = 1.e-5
        # Scale by the channel standard deviation to compare in standardized coordinates.
        movement = torch.eye(256,dtype=torch.float64).reshape(256,2,128)*sd[:128].double()*h
        diff = (value(center+movement)-value(center-movement))/(2*h)
        err = float(torch.max(torch.abs(diff.reshape(2,128)-beta*sd[:128].double())))
        assert err<2.e-8
    return dict(center=targets.tolist(),slope=beta.tolist(),reference=margin.item(),error=err)


def line(model,x):
    x = np.asarray(x,dtype=float)
    if x.ndim!=3 or x.shape[1:]!=(50,129) or not np.isfinite(x).all():
        raise ValueError('invalid stock array')
    if not ((x[:,:40,-1]==1.).all() and (x[:,40:,-1]==-1.).all()):
        raise ValueError('unexpected side')
    center,beta = (np.asarray(model[k],float) for k in ('center','slope'))
    if center.shape!=(2,128) or beta.shape!=center.shape:
        raise ValueError('invalid affine head')
    parts = []
    for j,r in enumerate((x[:,:40,:128],x[:,40:,:128])):
        q = np.sum((r-center[j])*beta[j],axis=2)/r.shape[1]
        np.testing.assert_allclose(q.sum(1),(r.mean(1)-center[j])@beta[j],atol=1e-10,rtol=0)
        parts.append(q)
    result = np.concatenate(parts,axis=1)
    return result.sum(1)+model['reference'],result


def curve(spec,x):
    model = Layer('RESID')
    model.load_state_dict({k:torch.tensor(v,dtype=torch.float32) for k,v in spec['params'].items()})
    model.eval()
    with torch.inference_mode():
        z = (x-torch.tensor(spec['mu']))/torch.tensor(spec['sd'])
        return (model(z)/2.).double().numpy()


def resume(folder):
    torch.manual_seed(77)
    x = torch.randn(12,50,129)
    x[:,:40,-1],x[:,40:,-1] = 1.,-1.
    y = torch.rand(12).round()
    data = (x,y,torch.ones(12),x[:5],y[:5])
    a = fit(data,42,folder/'full.pt',14)
    file = folder/'resume.pt'
    for k in (3,10,12,14):
        if file.exists() and torch.load(file,weights_only=True,map_location='cpu')['step']>k:
            continue
        b = fit(data,42,file,k)
    def equal(u,v):
        if torch.is_tensor(u):
            return torch.equal(u,v)
        if isinstance(u,dict):
            return u.keys()==v.keys() and all(equal(u[k],v[k]) for k in u)
        return u==v
    assert equal(a,b)
    t = tangent(a['winner'],x.numpy(),torch.zeros(129),torch.ones(129))
    values,parts = line(t,x.numpy())
    change = np.r_[np.arange(40)[::-1],np.arange(40,50)[::-1]]
    altered,moved = line(t,x.numpy()[:,change])
    np.testing.assert_allclose(values,altered,atol=1e-12,rtol=0)
    np.testing.assert_allclose(parts[:,change],moved,atol=1e-12,rtol=0)
    return t['error']

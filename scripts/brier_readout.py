"""Two fresh per-basket decision heads. Training and selection both minimize squared probability error."""
from copy import deepcopy
from pathlib import Path
import hashlib

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ARMS = ('RATIO','RESID')


class Layer(nn.Module):
    def __init__(self,mode):
        super().__init__()
        if mode not in ARMS:
            raise ValueError(mode)
        self.mode = mode
        self.proj = nn.Linear(129,32)
        if mode=='RESID':
            self.norm = nn.LayerNorm(32)
            self.ffn = nn.Sequential(nn.Linear(32,64),nn.GELU(),nn.Linear(64,32))
            self.final_norm = nn.LayerNorm(32)
        self.output = nn.Linear(64,1)

    def pool(self,x):
        v = self.proj(x)
        return torch.stack((v[:,:40].mean(1),v[:,40:].mean(1)),dim=1)

    def factors(self,p):
        if self.mode=='RATIO':
            return F.layer_norm(p,(32,),eps=1.e-5)
        h = self.norm(p)
        return self.final_norm(h+self.ffn(h))

    def forward(self,x,pooled=False):
        return self.output(self.factors(x if pooled else self.pool(x)).flatten(1)).flatten()

    def explain(self,x):
        q = self.factors(self.pool(x))
        terms = torch.sum(q*self.output.weight.view(1,2,32),dim=2)
        bias = self.output.bias.expand(len(q))
        z = self(x)
        torch.testing.assert_close(terms.sum(1)+bias,z,rtol=0.,atol=6.e-7)
        return torch.column_stack([terms,bias,z])


def validate(x,y,w,v,vy):
    if x.ndim!=3 or x.shape[1:]!=(50,129) or v.shape[1:]!=x.shape[1:] or len(x)!=len(y) or len(y)!=len(w):
        raise ValueError('unaligned stock vectors')
    if y.ndim!=1 or vy.ndim!=1 or len(v)!=len(vy) or not len(y) or not len(vy):
        raise ValueError('unaligned labels')
    if not all(torch.isfinite(t).all() for t in (x,y,w,v,vy)):
        raise ValueError('missing observation')
    if not all(((g==0.)|(g==1.)).all() for g in (y,vy)) or not w.gt(0.).all():
        raise ValueError('expected binary labels and positive weights')


def data(path):
    with np.load(path,allow_pickle=False) as f:
        base = f['base']
        pooled = base.reshape(-1,129)
        mu,sd = pooled.mean(0),pooled.std(0)+1.e-6
        inputs,train_labels,fraction = f['aug_x'],f['aug_y'],f['aug_w']
        np.testing.assert_array_equal(base,inputs[:473])
        np.testing.assert_array_equal(f['y'],train_labels[:473])
        assert np.isfinite(train_labels).all() and np.isfinite(f['vy']).all()
        assert len(train_labels)==1181 and len(f['vy'])==123
        assert (fraction==1.).sum()==237 and abs(fraction.sum()-473)<.0001
        args = [torch.from_numpy(v).float() for v in
                ((inputs-mu)/sd,train_labels>0.,fraction,(f['vx']-mu)/sd,f['vy']>0.)]
        validate(*args)
    return args,torch.from_numpy(mu),torch.from_numpy(sd)


def train(mode,seed,tensors,path,stop=100):
    validate(*tensors)
    x,y,w,v,vy = tensors
    torch.manual_seed(seed)
    model = Layer(mode)
    opt = torch.optim.Adam(model.parameters(),lr=.001,weight_decay=.01)
    fingerprint = hashlib.sha256()
    for t in tensors:
        fingerprint.update(t.contiguous().numpy().tobytes())
    key = [mode,seed,fingerprint.hexdigest()]
    state = dict(key=key,steps=0,trace=[],best=float('inf'),chosen=0)
    if path.exists():
        state = torch.load(path,map_location='cpu',weights_only=True)
        if state['key']!=key or state['steps']!=len(state['trace']) or state['steps']>stop:
            raise ValueError('checkpoint identity or stage mismatch')
        model.load_state_dict(state['latest'])
        opt.load_state_dict(state['optimizer'])
        torch.set_rng_state(state['rng'])
    frozen = None
    for step in range(state['steps']+1,stop+1):
        if step>10 and frozen is None:
            model.proj.requires_grad_(False)
            with torch.no_grad():
                frozen = model.pool(x)
        z = model(x) if frozen is None else model(frozen,pooled=True)
        loss = (w*(z.sigmoid()-y).square()).sum()/w.sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            score = float((model(v).sigmoid()-vy).square().mean())
        assert np.isfinite([float(loss.item()),score]).all()
        state['trace'].append([float(loss.item()),score])
        if score<state['best']:
            state.update(chosen=step,best=score,params=deepcopy(model.state_dict()))
        if step==10:
            state['projection'] = deepcopy(model.proj.state_dict())
        state.update(steps=step,latest=model.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state())
        tmp = path.with_suffix('.temp')
        torch.save(state,tmp)
        tmp.replace(path)
    assert int(np.argmin(np.asarray(state['trace'])[:,1]))+1==state['chosen']
    if stop>=10:
        assert all(torch.equal(v,model.proj.state_dict()[k]) for k,v in state['projection'].items())
    return state


def pack(mode,seed,cp,mu,sd):
    assert cp['steps']==len(cp['trace'])==100 and cp['key'][:2]==[mode,seed]
    return dict(arm=mode,seed=seed,chosen=cp['chosen'],score=cp['best'],
                center=mu.tolist(),scale=sd.tolist(),trace=cp['trace'],
                params={k:v.tolist() for k,v in cp['params'].items()})


def explain(spec,x):
    model = Layer(spec['arm'])
    model.load_state_dict({k:torch.tensor(v,dtype=torch.float32) for k,v in spec['params'].items()})
    model.eval()
    if x.ndim!=3 or x.shape[1:]!=(50,129) or not torch.isfinite(x).all():
        raise ValueError('expected weekly 40+10 stock inputs with 129 features')
    with torch.inference_mode():
        z = (x.float()-torch.tensor(spec['center']))/torch.tensor(spec['scale'])
        values = model.explain(z)
        assert torch.isfinite(values).all()
        if spec['arm']=='RATIO':
            # Direct evaluation of the two normalized affine contributions in float64.
            avg = torch.stack((z[:,:40].double().mean(1),z[:,40:].double().mean(1)),dim=1)
            p = avg@model.proj.weight.double().T+model.proj.bias.double()
            p = p-p.mean(2,keepdim=True)
            denom = torch.sqrt((p*p).mean(2)+1.e-5)
            legs = (p*model.output.weight.double().view(1,2,32)).sum(2)/denom
            torch.testing.assert_close(legs,values[:,:2].double(),rtol=0.,atol=2.e-6)
    return values.numpy().astype(float)


def resume(directory):
    torch.manual_seed(143)
    x = torch.randn(20,50,129)
    y = torch.rand(20).round()
    data = (x,y,torch.ones(20),x[3:10],y[3:10])
    def equal(a,b):
        if isinstance(a,dict):
            return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
        if torch.is_tensor(a):
            return torch.equal(a,b)
        return a==b
    for mode in ARMS:
        full = train(mode,42,data,Path(directory)/(mode+'_full.pt'),14)
        file = Path(directory)/(mode+'_resume.pt')
        for n in [4,10,11,14]:
            if file.exists() and torch.load(file,weights_only=True,map_location='cpu')['steps']>n:
                continue
            partial = train(mode,42,data,file,n)
        assert equal(full,partial)
    return True

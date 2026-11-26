import copy,hashlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
MODES={"f10":10}
class LegPool(nn.Module):
    def __init__(self, two_queries):
        super().__init__()
        self.proj = nn.Linear(129, 32)
        self.two_queries = two_queries
        if two_queries:
            self.query = nn.Parameter(torch.randn(1, 2, 32) * .02)
            self.cross = nn.MultiheadAttention(32, 4, batch_first=True)
        self.norm = nn.LayerNorm(32)
        self.ffn = nn.Sequential(nn.Linear(32, 64), nn.GELU(), nn.Linear(64, 32))
        self.final_norm = nn.LayerNorm(32)
        self.output = nn.Linear(64, 1)

    def pool(self, h):
        long, short = h[:, :40], h[:, 40:]
        if self.two_queries:
            q = self.query.expand(len(h), -1, -1)
            legs = [self.cross(q[:, i:i+1], leg, leg, need_weights=False)[0]
                    for i, leg in enumerate((long, short))]
            pooled = q + torch.cat(legs, dim=1)
        else:
            pooled = torch.stack((long.mean(1), short.mean(1)), dim=1)
        return pooled

    def forward(self, x):
        pooled = self.norm(self.pool(self.proj(x)))
        return self.output(self.final_norm(pooled + self.ffn(pooled)).flatten(1))

def tensor_sha(state):
    h=hashlib.sha256()
    for k in sorted(state):h.update(k.encode());h.update(state[k].detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def fit(x,y,w,vx,vy,mu,sd,seed,family,suffix,mode,encoder_sha,trace,snapshots,checks,budget=100):
    arm=f'{family}_{suffix}_{mode}';after=MODES[mode]
    xx=torch.from_numpy((x-mu)/sd);vv=torch.from_numpy((vx-mu)/sd)
    yy=torch.tensor(y>0,dtype=torch.float32);vt=torch.tensor(vy>0,dtype=torch.float32);wt=torch.tensor(w,dtype=torch.float32)
    assert len(vy)==123 and np.isclose(w.sum(),473)
    torch.manual_seed(seed);head=LegPool(False)
    opt=torch.optim.Adam(head.parameters(),lr=.001,weight_decay=.01);best=np.inf
    z=head(xx).flatten();canonical=(F.binary_cross_entropy_with_logits(z,yy,reduction='none')*wt).sum()/473
    closed=((F.softplus(z)-yy*z)*wt).sum()/473;grad=torch.autograd.grad(canonical,z)[0];analytic=(torch.sigmoid(z)-yy)*wt/473
    torch.testing.assert_close(canonical,closed,atol=2e-6,rtol=2e-6);torch.testing.assert_close(grad,analytic,atol=1e-8,rtol=1e-6)
    check=dict(arm=arm,seed=seed,initial_loss=float(canonical),closed_form_error=float((canonical-closed).abs()),gradient_error=float((grad-analytic).abs().max()))
    del z,canonical,closed,grad,analytic
    def snapshot(step):snapshots.append(dict(arm=arm,family=family,suffix=suffix,mode=mode,seed=seed,step=step,model_sha256=tensor_sha(head.state_dict()),projection_sha256=tensor_sha(head.proj.state_dict())))
    snapshot(0);frozen=None
    for step in range(1,budget+1):
        if after is not None and step==after+1:head.proj.requires_grad_(False);frozen=[p.detach().clone() for p in head.proj.parameters()]
        opt.zero_grad();loss=(F.binary_cross_entropy_with_logits(head(xx).flatten(),yy,reduction='none')*wt).sum()/473
        loss.backward();opt.step()
        with torch.no_grad():value=F.binary_cross_entropy_with_logits(head(vv).flatten(),vt).item()
        trace.append(dict(arm=arm,family=family,suffix=suffix,mode=mode,head_seed=seed,step=step,train_bce=float(loss),val_bce=value))
        if value<best:best=value;chosen=step;state=copy.deepcopy(head.state_dict())
        if step in (10,30,100,budget):snapshot(step)
        if frozen is not None:assert all(torch.equal(a,b) for a,b in zip(frozen,head.proj.parameters()))
    assert all(p.requires_grad==(after is None) for p in head.proj.parameters())
    check['frozen_projection_max_error']=0. if frozen is None else max(float((a-b).abs().max()) for a,b in zip(frozen,head.proj.parameters()))
    checks.append(check)
    path=OUT/f'{arm}_s{seed}.pt';torch.save(dict(state=state,mu=torch.from_numpy(mu),sd=torch.from_numpy(sd),head_seed=seed,encoder_seed=seed,encoder_sha256=encoder_sha,freeze_after=after),path);record(path)
    print(arm,seed,'selected',chosen,'val',best,flush=True)
    return dict(arm=arm,family=family,suffix=suffix,mode=mode,encoder_seed=seed,encoder_sha256=encoder_sha,freeze_after=after,step=chosen,val_bce=best,path=str(path))

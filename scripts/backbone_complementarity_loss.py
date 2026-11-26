"""End-to-end basket supervision. Copied into the experiment's frozen package."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import softplus

LONG, SHORT = 20, 10
SIGMA, NOISE_PAIRS = .15, 8


def hard_books(score, available, eligible, long_n=LONG, short_n=SHORT):
    li = score.masked_fill(~available, -torch.inf).topk(long_n).indices
    lm = available.expand_as(score).gather(-1, li)
    kept = torch.zeros_like(score, dtype=torch.bool).scatter_(-1, li, lm)
    can_short = eligible & available & ~kept
    si = (-score).masked_fill(~can_short, -torch.inf).topk(short_n).indices
    return (li, lm, available & ~kept), (si, can_short.gather(-1, si), can_short.scatter(-1, si, False))


def payoff(score, available, eligible, returns, borrow, weak):
    long, short = hard_books(score, available, eligible)
    r = returns.expand_as(score)
    l = (r.gather(-1, long[0]) * long[1]).sum(-1) / LONG
    s = ((-r.gather(-1, short[0]) - borrow[:, None]) * short[1]).sum(-1) / SHORT
    mean = -(l+s)/2
    joint = mean + ((.02-s).relu()*weak[:, 0] + (.02-l).relu()*weak[:, 1])/2
    return mean, joint


def gaussian_surrogates(score, noise, value, divisor, sigma=SIGMA):
    plus, minus = value(score.detach() + sigma * noise), value(score.detach() - sigma * noise)
    terms = []
    for a, b in zip(plus, minus):
        grad = ((a-b)[..., None] * noise).mean(0) / (2*sigma*divisor)
        level = ((a+b)/2).mean(0).sum() / divisor
        terms.append(level + ((score-score.detach())*grad).sum())
    return terms


def boundary_ranknet(score, available, eligible, returns, divisor):
    objectives = []
    for signal, utility, (ids, inside, outside), k in zip(
            (score, -score), (returns, -returns),
            hard_books(score.detach(), available, eligible), (LONG, SHORT)):
        gain = utility.gather(-1, ids).unsqueeze(-1) - utility.unsqueeze(1)
        diff = signal.gather(-1, ids).unsqueeze(-1) - signal.unsqueeze(1)
        weight = gain.abs().clamp_max(.20)/k * inside.unsqueeze(-1) * outside.unsqueeze(1)
        objectives.append(((weight*softplus(-gain.sign()*diff)).sum((1,2)) /
                           weight.sum((1,2)).clamp_min(1e-8)).sum()/divisor)
    return sum(objectives)/2


class PortfolioAuxiliary:
    def __init__(self, cfg, data, device, run):
        self.kind = cfg["portfolio_auxiliary"]
        self.seed = cfg["seed"]
        self.device = device
        path = Path(cfg["portfolio_input"])
        with path.open("rb") as file:
            assert hashlib.file_digest(file, "sha256").hexdigest() == cfg["portfolio_input_sha256"]
        with np.load(path) as cache:
            np.testing.assert_array_equal(cache["dates"], np.asarray(data[6], dtype="datetime64[ns]"))
            np.testing.assert_array_equal(cache["symbols"], np.asarray(data[7], dtype=str))
            self.active = cache["active"]
            self.arrays = [torch.from_numpy(cache[k]).to(device) for k in
                           ("eligible", "returns", "borrow", "weak")]
        self.path = Path(run)/"portfolio_gradient_scale.json"
        self.scale = json.loads(self.path.read_text(encoding="utf8"))["scale"] if self.path.exists() else None

    def loss(self, base, scores, available, temporal, ts, epoch):
        active = self.active[ts]
        if not active.any():
            return base
        idx = np.asarray(ts)[active]
        s = scores[active]
        mask = available[active]
        n = mask.sum(-1,keepdim=True).clamp_min(1)
        centered = s - (s*mask).sum(-1,keepdim=True)/n
        z = centered/((centered.detach().square()*mask).sum(-1,keepdim=True)/n).sqrt().clamp_min(.03)
        eligible, returns, borrow, weak = (x[idx] for x in self.arrays)
        if self.kind == "rank":
            penalty = reference = boundary_ranknet(z, mask, eligible, returns, len(ts))
        else:
            stream = torch.Generator(device=self.device).manual_seed(self.seed + epoch*100_003 + ts[0])
            noise = torch.randn((NOISE_PAIRS,*z.shape),generator=stream,device=self.device,dtype=z.dtype)
            mean, joint = gaussian_surrogates(z, noise, lambda x: payoff(x,mask,eligible,returns,borrow,weak), len(ts))
            reference, penalty = mean, joint if self.kind=="joint" else mean
        if self.scale is None:
            base_grad = torch.autograd.grad(base,temporal,retain_graph=True)[0].norm().item()
            ref_grad = torch.autograd.grad(reference,temporal,retain_graph=True)[0].norm().item()
            assert np.isfinite([base_grad,ref_grad]).all() and min(base_grad,ref_grad)>0
            self.scale = .25*base_grad/ref_grad
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(dict(scale=self.scale, epoch=epoch+1, weeks=idx.tolist(),
                                           baseline_norm=base_grad, auxiliary_norm=ref_grad),indent=2),encoding="utf8")
            tmp.replace(self.path)
            print(f"Initial portfolio scale {self.kind} = {self.scale:.8g}",flush=True)
        return base+self.scale*penalty


def self_check():
    # Two choices with Gaussian noise have a known derivative from the normal density.
    from math import exp, pi, sqrt
    g = torch.Generator().manual_seed(42)
    scores = torch.tensor([[.04, 0.]], dtype=torch.float64, requires_grad=True)
    noise = torch.randn((125_000,1,2),dtype=scores.dtype,generator=g)
    result, = gaussian_surrogates(scores,noise,lambda x: ((x[...,0]>x[...,1]).double(),),1)
    result.backward()
    z = .04/(sqrt(2)*SIGMA)
    expected = exp(-z*z/2)/(sqrt(2*pi)*sqrt(2)*SIGMA)
    torch.testing.assert_close(scores.grad,torch.tensor([[expected,-expected]],dtype=scores.dtype),rtol=.025,atol=.04)
    s = torch.arange(30.).reshape(1,-1).requires_grad_()
    avail = torch.ones_like(s,dtype=torch.bool)
    elig = avail.clone()
    elig[:, :4] = False
    l, sh = hard_books(s,avail,elig)
    assert len(set(l[0][l[1]].tolist()) & set(sh[0][sh[1]].tolist())) == 0
    assert l[1].sum()==20 and sh[1].sum()==6 and elig.gather(-1,sh[0])[sh[1]].all()
    returns=s.detach()/1000
    loss=boundary_ranknet(s,avail,elig,returns,1)
    assert torch.autograd.grad(loss,s)[0].abs().sum()>0
    a,b=payoff(s,avail,elig,returns,torch.zeros(1),torch.tensor([[2.,0.]]))
    assert b>a
    print("Pass: hard quotas, exclusion, boundary gradient, antithetic gradient and directional penalty.",flush=True)

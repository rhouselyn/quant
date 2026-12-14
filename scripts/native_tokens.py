"""A single stock selector and multi-task allocator with endogenous supervision."""
import math

import torch
from torch import nn
from torch.nn import functional as F

import native_core as stock

ARMS = ('ALT','PAR','SEP','LALT','LPAR','LSEP')
DIM = 32
HEADS = 4
BUY = stock.LONG
SELL = stock.SHORT
K = BUY+SELL
STEPS = 20


class Attention(nn.Module):
    """Explicit heads keep the ALT/PAR ablation on exactly the same arithmetic path."""
    def __init__(self):
        super().__init__()
        self.q = nn.Linear(DIM,DIM)
        self.k = nn.Linear(DIM,DIM)
        self.v = nn.Linear(DIM,DIM)
        self.out = nn.Linear(DIM,DIM)

    def forward(self,x,y,local=False):
        def split(h):
            return h.reshape(h.shape[0],h.shape[1],HEADS,DIM//HEADS).transpose(1,2)
        q,k,v = split(self.q(x)),split(self.k(y)),split(self.v(y))
        z = (q@k.transpose(-1,-2))/math.sqrt(DIM//HEADS)
        if local:
            m = torch.eye(x.size(1),device=x.device,dtype=torch.bool)
            z = z.masked_fill(~m,-torch.inf)
        attention = torch.softmax(z,dim=-1)
        return self.out((attention@v).transpose(1,2).reshape_as(x)),attention


class Interaction(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.LayerNorm(DIM)
        self.b = nn.LayerNorm(DIM)
        self.cross = Attention()
        self.tasks = Attention()
        self.ff = nn.Sequential(nn.LayerNorm(DIM),nn.Linear(DIM,2*DIM),nn.GELU(),nn.Linear(2*DIM,DIM))

    def forward(self,tokens,memory,mode):
        pull,alpha = self.cross(self.a(tokens),memory)
        base = tokens if mode=='PAR' else tokens+pull
        q = self.b(base)
        exchange,beta = self.tasks(q,q,local=mode=='SEP')
        z = tokens+pull+exchange
        return z+self.ff(z),alpha,beta


def units(tilt):
    """Bound each position around its own side's unit allocation while preserving mass."""
    parts = []
    for x in tilt.split((BUY,SELL),dim=1):
        parts.append((1.+.25*(x-x.mean(1,keepdim=True)))/x.size(1))
    return torch.cat(parts,1)


def weights(unit,share):
    return torch.cat((unit[:,:BUY]*share[:,None],unit[:,BUY:]*(1.-share[:,None])),1)


class Decisions(nn.Module):
    def __init__(self,arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        self.mode = arm.removeprefix('L')
        self.stocks = stock.Stocks()
        self.stocks.requires_grad_(not arm.startswith('L'))
        self.context = nn.Linear(6,DIM)
        self.task = nn.Parameter(torch.randn(4,DIM)*.15)
        self.mem = nn.Sequential(nn.Linear(stock.WIDTH+3,DIM),nn.LayerNorm(DIM))
        self.layers = nn.ModuleList(Interaction() for _ in range(2))
        self.out = nn.LayerNorm(DIM)
        self.d = nn.Linear(DIM,1)
        self.u = nn.Linear(DIM,DIM)
        self.p = nn.Linear(DIM,DIM)
        self.residual = nn.Linear(DIM,1)
        self.risk = nn.Linear(DIM,2)
        self.register_buffer('side',torch.tensor([1.]*BUY+[-1.]*SELL))

    def forward(self,history,context,long_pool,short_pool):
        # No membership or label is provided by the caller. Selection precedes all task outputs.
        features,raw,up = self.stocks(history)
        ids = stock.choose(raw,long_pool,short_pool)
        scores = stock.gather(raw,ids)
        rise = stock.gather(up,ids)
        side = self.side.expand_as(scores)
        features = stock.gather(features,ids)
        memory = self.mem(torch.cat((features,torch.stack((scores,rise,side),-1)),dim=2))
        h = self.task[None]+self.context(context)[:,None,:]
        for layer in self.layers:
            h,alpha,beta = layer(h,memory,self.mode)
        d,u,p,r = self.out(h).unbind(1)
        direction = self.d(d).squeeze(-1)
        prob = rise+(memory*self.u(u)[:,None]).sum(2)/math.sqrt(DIM)
        position = (memory*self.p(p)[:,None]).sum(2)/math.sqrt(DIM)
        adjust = .5*torch.tanh(self.residual(p).squeeze(-1))
        risk = F.softplus(self.risk(r))
        price = .5*side*(2*prob.sigmoid()-1.)
        tilt = torch.tanh(position+price)
        unit = units(tilt)
        shift = .5*(risk[:,1]-risk[:,0])
        share = (2*direction+adjust+shift).sigmoid()
        return dict(ids=ids,score=scores,stock_up=rise,up=prob,d=direction,p=position,risk=risk,
                    price=price,tilt=tilt,adjust=adjust,shift=shift,share=share,unit=unit,
                    target=weights(unit,share),cross=alpha.mean(1),tasks=beta.mean(1))


def create(arm,seed,device,warm=None):
    stock.deterministic(seed,device)
    net = Decisions(arm)
    if warm is not None:
        net.stocks.load_state_dict(torch.load(warm,weights_only=True,map_location='cpu'))
    net = net.to(device)
    groups = [dict(params=[p for name,p in net.named_parameters() if not name.startswith('stocks.')],lr=.0003)]
    if not arm.startswith('L'):
        groups.append(dict(params=list(net.stocks.parameters()),lr=.00001))
    return net,torch.optim.AdamW(groups,weight_decay=.01,foreach=False)


def mature(ready,decision,active,cut):
    """Strict Shanghai publication time. A row with an unfinished holding is never consumed."""
    if ready.shape!=decision.shape or decision.shape!=active.shape:
        raise ValueError('misaligned clocks')
    if not ((ready>decision).all() and (decision[1:]>decision[:-1]).all() and (ready[1:]>=ready[:-1]).all()):
        raise ValueError('invalid publication order')
    return active&(ready<cut)&(decision<cut)


def outcomes(ids,settled):
    def lookup(x):
        return torch.cat((x[:,0].gather(1,ids[:,:BUY]),x[:,1].gather(1,ids[:,BUY:])),dim=1)
    fill = lookup(settled['fill'])
    ret = lookup(settled['asset'])
    observed = fill&torch.isfinite(ret)
    asset = torch.where(observed,ret,0.).double()
    days = settled['days'].double()
    long = ((asset[:,:BUY]-.001)*fill[:,:BUY]).mean(1)
    short = ((-asset[:,BUY:]-.001-days[:,None]*.0835/365)*fill[:,BUY:]).mean(1)
    legs = torch.stack((long,short),dim=1)
    label = .5+.5*(long-short).sign()
    return dict(asset=asset,fill=fill,known=observed,rise=(asset>0.),days=days,
                direction=label,downside=(-legs).relu()/.03,legs=legs)


def net_path(ids,unit,actual,fee=10,rate=.0835):
    """Exact sparse replay. A new short in last week's long is still a new transaction."""
    held = unit.double()*actual['fill']
    asset = actual['asset']
    gross = (held[:,:BUY]*asset[:,:BUY]).sum(1)-(held[:,BUY:]*asset[:,BUY:]).sum(1)
    borrow = held[:,BUY:].sum(1)*actual['days']*rate/365.
    underlying = held*(1.+asset)
    side = torch.arange(K,device=ids.device)>=BUY
    same = (ids[1:,:,None]==ids[:-1,None,:])&(side[:,None]==side[None,:])
    carried = torch.bmm(same.double(),underlying[:-1,:,None]).squeeze(-1)
    dropped = (underlying[:-1]*(~same.any(1))).sum(1)
    turns = [held[0].sum()]
    before = gross-borrow
    factor = 1.+before[0]-turns[0]*(fee/1.e4)
    for w,prior,extra,ret in zip(held[1:].unbind(),carried.unbind(),dropped.unbind(),before[1:].unbind(),strict=True):
        turn = (w-prior/factor).abs().sum()+extra/factor
        turns.append(turn)
        factor = 1.+ret-turn*(fee/1.e4)
    turnover = torch.stack(turns)
    net = before-turnover*(fee/1.e4)
    if not (torch.isfinite(net).all() and (1.+net>0).all()):
        raise ValueError('invalid NAV')
    return net,turnover


def objective(out,actual):
    direction = F.binary_cross_entropy_with_logits(out['d'],actual['direction'].float())
    up = F.binary_cross_entropy_with_logits(out['up'],actual['rise'].float(),reduction='none')
    valid = actual['known']
    up = ((up*valid).sum(1)/valid.sum(1).clamp_min(1)).mean()
    risk = F.smooth_l1_loss(out['risk'],actual['downside'].float())
    net,turn = net_path(out['ids'],out['target'],actual)
    sizing = (-torch.log1p(net)+3.*(-net).relu().square()).mean()
    terms = torch.stack((direction,.25*up,.25*risk,25.*sizing))
    return terms,net,turn

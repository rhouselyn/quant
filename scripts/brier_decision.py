"""Offline decision from three newly trained heads. No BCE parameters, labels or orders API.

A fresh .npz may contain just x42, x43, x44 (each 50 by 129). The last
column must mark 40 long (+1) and 10 short (-1) tokens. Optional Unicode
arrays symbols[50], b0[20], p6[10] identify inputs and actual order lists.
"""
import argparse
import csv
from datetime import date
import hashlib
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT/'docs/evidence'
STUDY = EVIDENCE/'20261214_brier_switch'
TRANSFER = EVIDENCE/'20261214_bce_transfer'
POLICIES = EVIDENCE/'20261213_policy_rebuild'
MEMBERS = (42,43,44)
SIZES = (40,10)
ARMS = ('RATIO','RESID')
MATCHED = EVIDENCE/'20261214_matched_loss'
OTHER = ('SQUARE','ROOT','PROB')


def source(arm):
    if arm in OTHER:
        return MATCHED
    if arm in ARMS:
        return STUDY
    raise ValueError('unknown decision layer')


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def locked(folder,name):
    digest = json.loads((folder/'archive.json').read_text(encoding='utf8'))[name]
    p = folder/name
    if sha(p)!=digest:
        raise ValueError('archive checksum failed for '+name)
    return p.read_text(encoding='utf-8-sig')


def read_models(arm):
    folder = source(arm)
    output = {}
    for seed in MEMBERS:
        raw = json.loads(locked(folder,f'fit_{seed}.json'))[arm]
        expected = 'RESID' if arm in OTHER else arm
        if (raw.get('objective',arm)!=arm or raw['seed']!=seed or raw['arm']!=expected
                or raw['chosen']!=1+int(np.argmin(np.asarray(raw['trace'])[:,1]))):
            raise ValueError('inconsistent selection record')
        output[seed] = raw
    return output


def normalize(a):
    centered = a-a.mean(axis=-1,keepdims=True)
    scale = np.sqrt(np.mean(centered**2,axis=-1,keepdims=True)+1e-5)
    values = centered/scale

    def back(g):
        return (g-g.mean(-1,keepdims=True)-values*(values*g).mean(-1,keepdims=True))/scale
    return values,back


def function(point,p,arm):
    """Two scalar leg outputs and their gradients w.r.t. projected leg means."""
    def linear(u,key):
        return u@p[key+'.weight'].T+p[key+'.bias']
    g = p['output.weight'].reshape(2,32)
    value,back = normalize(point)
    if arm=='RATIO':
        return (value*g).sum(-1),back(g)
    h = value*p['norm.weight']+p['norm.bias']
    pre = linear(h,'ffn.0')
    erf = np.fromiter((math.erf(z) for z in (pre/math.sqrt(2.)).flat),float,count=pre.size).reshape(pre.shape)
    prob = .5*(1.+erf)
    unit,second = normalize(h+linear(pre*prob,'ffn.2'))
    val = unit*p['final_norm.weight']+p['final_norm.bias']
    q = second(g*p['final_norm.weight'])
    slope = prob+pre*np.exp(-.5*pre**2)/math.sqrt(2.*math.pi)
    dq = q+((q@p['ffn.2.weight'])*slope)@p['ffn.0.weight']
    return (val*g).sum(-1),back(dq*p['norm.weight'])


def attribute(spec,x):
    """Hold the side flags fixed. Integrate from training means to today's tokens."""
    x = np.asarray(x,float)
    if x.shape!=(50,129) or not np.isfinite(x).all() or not np.array_equal(x[:,-1],np.repeat([1.,-1.],SIZES)):
        raise ValueError('invalid 40/10 inputs or side flags')
    mu,sd = (np.asarray(spec[k],float) for k in ('center','scale'))
    if mu.shape!=(129,) or sd.shape!=(129,) or not (sd>0).all():
        raise ValueError('invalid training normalization')
    p = {k:np.asarray(v,float) for k,v in spec['params'].items()}
    standardized = (x-mu)/sd
    neutral = p['proj.bias']+standardized[[0,40],-1,None]*p['proj.weight'][:,-1]
    moves = (standardized[:,:-1]@p['proj.weight'][:,:-1].T)/np.repeat(SIZES,SIZES)[:,None]
    delta = np.stack((moves[:40].sum(0),moves[40:].sum(0)))
    base,_ = function(neutral,p,spec['arm'])
    legs,_ = function(neutral+delta,p,spec['arm'])
    # Integrate the gradient on the straight path. Sum over names must recover both leg changes.
    for order in (16,32,64,128,256,512):
        points,w = np.polynomial.legendre.leggauss(order)
        path = neutral+(points[:,None,None]+1.)*.5*delta
        _,jac = function(path,p,spec['arm'])
        mean = (w[:,None,None]*jac).sum(0)*.5
        parts = (moves*np.repeat(mean,SIZES,axis=0)).sum(1)
        error = max(abs(base+np.array([parts[:40].sum(),parts[40:].sum()])-legs))
        if error<1.e-9:
            break
    else:
        raise ArithmeticError('attribution failed the reconstruction check')
    bias = float(p['output.bias'][0])
    return dict(seed=spec['seed'],step=spec['chosen'],long=float(legs[0]),short=float(legs[1]),
                bias=bias,score=float(legs.sum())+bias,reference=float(base.sum())+bias,
                contributions=parts.tolist(),reconstruction_error=float(error))


def unique(names,n):
    if names is None:
        return None
    a = np.asarray(names)
    if a.shape!=(n,) or a.dtype.kind!='U' or len(set(a))!=n or any(not s.strip() for s in a):
        raise ValueError('expected distinct stock names')
    return a.tolist()


def explain(models,data):
    names = unique(data.get('symbols'),50)
    b0,p6 = unique(data.get('b0'),20),unique(data.get('p6'),10)
    if (b0 is None)!=(p6 is None):
        raise ValueError('provide both B0 and P6 trade lists or neither')
    rows = [attribute(models[i],data[f'x{i}']) for i in MEMBERS]
    combined = {k:math.fsum(r[k] for r in rows)/len(rows) for k in ('long','short','bias','score','reference')}
    direction = combined['score']>0.
    contributions = np.mean([r.pop('contributions') for r in rows],axis=0)
    if abs(combined['reference']+contributions.sum()-combined['score'])>3.e-9:
        raise ArithmeticError('ensemble trace does not reconcile')
    tokens = [dict(leg='long' if i<40 else 'short',rank=i+1 if i<40 else i-39,
                   symbol=names[i] if names else None,contribution=float(v)) for i,v in enumerate(contributions)]
    orders = None
    if b0:
        portfolio = b0 if direction else p6
        orders = [dict(symbol=s,side=1 if direction else -1,weight=1./len(portfolio)) for s in portfolio]
    return dict(arm=models[42].get('objective',models[42]['arm']),**combined,choose_long=direction,heads=rows,
                tokens=sorted(tokens,key=lambda t:-abs(t['contribution'])),orders=orders)


def decision(day,arm):
    """Recreate a registered historical decision. This path only consults pretrade features and names."""
    phase = 'validation' if date.fromisoformat(day).year<=2020 else 'test'
    scenario = list(csv.DictReader(locked(source(arm),phase+'_scenarios.csv').splitlines()))
    eligible = [r for r in scenario if r['arm']==arm]
    rows = {r['date']:i for i,r in enumerate(eligible)}
    if day not in rows or len(rows)!=len(eligible):
        raise ValueError('no eligible registered decision on this date for this arm')
    idx = rows[day]
    manifest = json.loads(locked(source(arm),'manifest.json'))['files']
    data = {}
    for seed in MEMBERS:
        if phase=='validation':
            import torch
            path = ROOT/f'outputs/direction_head_v1/a001/val_{seed}.pt'
            if sha(path)!=manifest[str(path)]:
                raise ValueError('validation feature hash mismatch')
            x = torch.load(path,map_location='cpu',weights_only=True).numpy()
        else:
            path = ROOT/f'outputs/bce_old_roster_vectors_v1/old_s{seed}_data.npz'
            if sha(path)!=manifest[str(path)]:
                raise ValueError('historical feature hash mismatch')
            with np.load(path,allow_pickle=False) as f:
                x = f['hx']
        if len(x)!=len(eligible):
            raise ValueError('unaligned observation count')
        data[f'x{seed}'] = x[idx]
    if (TRANSFER/'archive.json').is_file():
        roster, = [r for r in csv.DictReader(locked(TRANSFER,'baskets.csv').splitlines()) if r['date']==day]
        data['symbols'] = roster['longs'].split('|')+roster['shorts'].split('|')
    observation_file = ('validation' if phase=='validation' else 'continuous')+'_observations.jsonl'
    obs, = [obj for obj in map(json.loads,locked(POLICIES,observation_file).splitlines()) if obj['date']==day]
    data.update(b0=list(obs['b0']),p6=obs['p6'])
    output = explain(read_models(arm),data)
    booked = eligible[idx]
    if (output['choose_long']!=(booked['choose_long']=='True') or
        max(abs(output[k]-float(booked[k])) for k in ('score','long','short','bias'))>4.e-6):
        raise ValueError('new inference and locked decision disagree')
    return dict(date=day,**output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--date',help='A registered decision date, YYYY-MM-DD')
    source.add_argument('--features',type=Path,help='New input, three matrices and optional stock names')
    parser.add_argument('--arm',choices=ARMS+OTHER)
    parser.add_argument('--top',default=5,type=int,help='Number of absolute token contributions to display, 0–50')
    args = parser.parse_args()
    if not 0<=args.top<=50:
        parser.error('top must be between 0 and 50')
    arm = args.arm
    if not arm:
        for folder in (MATCHED,STUDY):
            if (folder/'archive.json').exists():
                valid = json.loads(locked(folder,'summary.json'))['compatible']
                if valid:
                    arm = valid[0]
                    break
        if not arm:
            parser.error('no arm cleared the replacement threshold, use --arm for diagnostic replay')
    try:
        if args.features:
            with np.load(args.features,allow_pickle=False) as x:
                result = explain(read_models(arm),x)
        else:
            result = decision(args.date,arm)
    except (ValueError,KeyError) as e:
        parser.error(str(e))
    result['tokens'] = result['tokens'][:args.top]
    print(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2))


if __name__=='__main__':
    main()

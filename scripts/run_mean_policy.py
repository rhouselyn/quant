"""Position sizing from a gross leg spread, sensitivity to calendar years and actual L1 costs."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
import torch

import hybrid_portfolio as book
import hybrid_trial
from hybrid_persistent import O, OUT, ROOT, read, save, sha

BASE = O/'gaussian_direction_v1/a001'
ROSTER = O/'bce_old_roster_vectors_v1'
VALID = O/'direction_head_v1/a001'
SEEDS = (42,43,44)
NEEDS = ['gaussian_direction_a001_history']
PACKAGES = ('scikit-learn',)
CANDIDATES = ('UTILITY','STEP','BLEND')
ARMS = (*CANDIDATES,'RAW','HALF')
PROTOCOL = ROOT/'docs/research_20261213_mean_policy_protocol.md'


def inputs():
    prior = [BASE/k for k in ('complete.json','selection.json','fit.json','validation_signals.csv')]
    assert read(prior[0])['selection']==sha(prior[1])
    lock = read(prior[1])
    assert lock['fit']==sha(prior[2]) and lock['signals']==sha(prior[3])
    return prior+book.locked(BASE/'manifest.json',ROSTER/'dates.json',
        *(ROSTER/f'old_s{n}_data.npz' for n in SEEDS),*(VALID/f'val_{n}.pt' for n in SEEDS))


def arrays(phase,days=None):
    times = pd.DatetimeIndex(read(ROSTER/'dates.json')[phase])
    assert times.is_unique and times.is_monotonic_increasing
    blocks = []
    y = None
    for seed in SEEDS:
        with np.load(ROSTER/f'old_s{seed}_data.npz',allow_pickle=False) as data:
            if phase=='train':
                v = data['base']
                u = data['y'].astype(float)
                if y is not None:
                    np.testing.assert_array_equal(u,y)
                y = u
            elif phase=='validation':
                v = torch.load(VALID/f'val_{seed}.pt',weights_only=True,map_location='cpu').numpy()
                ix = days.get_indexer(times)
                assert len(ix)==123 and min(ix)>=0 and len(v)==len(days)==140
                np.testing.assert_array_equal(v[ix],data['vx'])
            else:
                assert len(days)==295 and days.equals(times)
                v = data['hx']
            assert v.shape[1:]==(50,129) and np.isfinite(v).all()
            blocks.extend([a.mean(1,dtype=np.float64) for a in (v[:,:40],v[:,40:])])
    return np.column_stack(blocks),y,times


def estimate(x,y):
    mean,s = x.mean(0),x.std(0)
    keep = s>0
    x = (x[:,keep]-mean[keep])/s[keep]
    u = (y-y.mean())/y.std()
    lw = LedoitWolf(assume_centered=True,store_precision=False).fit(np.column_stack([x,u]))
    cov = lw.covariance_
    w = y.std()*np.linalg.solve(cov[:-1,:-1],cov[:-1,-1])
    return dict(keep=keep.tolist(),center=mean[keep].tolist(),scale=s[keep].tolist(),
                MEAN=[float(y.mean()),w.tolist()],shrinkage=float(lw.shrinkage_))


def decompose(x,rule):
    valid = np.asarray(rule['keep'],bool)
    z = (x[:,valid]-rule['center'])/rule['scale']
    bias,w = rule['MEAN']
    attr = np.zeros_like(x,dtype=np.float64)
    attr[:,valid] = z*np.asarray(w)
    parts = attr.reshape(len(x),6,129).sum(-1)
    pred = bias+z@w
    np.testing.assert_allclose(pred,parts.sum(1)+bias,atol=1e-12,rtol=0)
    assert np.isfinite(pred).all()
    return pred,parts


def fit():
    x,y,days = arrays('train')
    assert len(days)==len(x)==len(y)==473 and days.max()==pd.Timestamp('2017-12-15')
    original = read(BASE/'fit.json')
    fresh = estimate(x,y)
    p,_ = decompose(x,original)
    q,_ = decompose(x,fresh)
    np.testing.assert_allclose(p,q,atol=1e-10,rtol=0)
    years = days.year.unique()
    reduced = {}
    for year in years:
        mask = days.year!=year
        reduced[str(year)] = estimate(x[mask],y[mask])
    assert len(reduced)>3
    save(OUT/'fit.json',dict(full=original,reduced=reduced,replication=float(abs(p-q).max()),
                             samples={str(v):int((days.year==v).sum()) for v in years}))
    print('deleted years',len(reduced),flush=True)


def estimates(phase,days):
    rule = read(OUT/'fit.json')
    x,_,_ = arrays(phase,days)
    m,parts = decompose(x,rule['full'])
    z = pd.DataFrame(parts,index=days,columns=[f's{s}_{a}' for s in SEEDS for a in ['long','short']])
    z['intercept'] = rule['full']['MEAN'][0]
    z['mu'] = m
    if phase=='validation':
        prev = pd.read_csv(BASE/'validation_signals.csv',usecols=['date','MEAN'],parse_dates=['date'])
        observed = prev.set_index('date').MEAN.dropna()
        assert observed.index.equals(days)
        np.testing.assert_allclose(observed.to_numpy(),m,atol=1e-12,rtol=0)
    estimates = []
    for year,r in rule['reduced'].items():
        pred,_ = decompose(x,r)
        z['excluding_'+year] = pred
        estimates.append(pred)
    p = np.stack(estimates,1)
    z['uncertainty'] = np.sqrt(((p-p.mean(1,keepdims=True))**2).sum(1)*(p.shape[1]-1)/p.shape[1])
    z['gross'] = z.mu-.08/52
    z['gap'] = z.gross+.12*7/365
    return z


def choose(gap,u,intercept,slope,binary):
    """Maximize a concave function by checking kinks and each quadratic piece."""
    def objective(s):
        return gap*s-u*(s-.5)**2-.003*np.abs(intercept+s*slope).sum()
    points = [0.,1.]
    if not binary:
        knots = -intercept[slope!=0]/slope[slope!=0]
        boundaries = np.unique(np.r_[0.,knots[(knots>0)&(knots<1)],1.])
        points = list(boundaries)
        if u>1e-15:
            for a,b in zip(boundaries,boundaries[1:]):
                cost = .003*np.sum(np.sign(intercept+(a+b)*.5*slope)*slope)
                s = .5+(gap-cost)/(2*u)
                if a<s<b:
                    points.append(s)
    best = max(points,key=objective)
    return float(best),float(objective(best))


def path(r,active,z,binary):
    last = {}
    sets = {d:p for d,p in r.groupby('date',sort=False)}
    rows = []
    for day,valid in active.items():
        if not valid:
            last = {}
            rows.append([0.,0.,0.])
            continue
        p = sets[day]
        long = {(s,side):w for s,side,w in p[['symbol','side','tail']].itertuples(index=False,name=None) if side==1}
        short = {(s,side):w for s,side,w in p[['symbol','side','tail']].itertuples(index=False,name=None) if side==-1}
        keys = sorted(last.keys()|long.keys()|short.keys())
        st = np.array([short.get(k,0.) for k in keys])
        lt = np.array([long.get(k,0.) for k in keys])
        a = st-np.array([last.get(k,0.) for k in keys])
        b = lt-st
        value,objective = choose(z.at[day,'gap'],z.at[day,'uncertainty'],a,b,binary)
        last = {k:v for k,v in zip(keys,st*(1-value)+lt*value) if v>0}
        rows.append([value,np.abs(a+value*b).sum(),objective])
    return pd.DataFrame(rows,index=active.index,columns=['share','expected_turn','objective'])


def make(phase,arms):
    r,active = book.roster(phase)
    z = estimates(phase,active.index[active]).reindex(active.index)
    assert z.mu.notna().equals(active)
    rules = {'HALF':.5,'RAW':z.mu.gt(0)}
    if 'UTILITY' in arms or 'BLEND' in arms:
        x = path(r,active,z,False)
        rules['UTILITY'] = x.share
        z = z.join(x.add_prefix('utility_'))
    if 'STEP' in arms:
        x = path(r,active,z,True)
        rules['STEP'] = x.share
        z = z.join(x.add_prefix('step_'))
    if 'BLEND' in arms:
        old = book.legacy(active.index,phase)
        assert old.notna().equals(active)
        rules['BLEND'] = .75*old.gt(0)+.25*rules['UTILITY']
    return pd.concat([book.decision(k,active,rules[k],'tail') for k in arms],ignore_index=True),z.reset_index()


def preflight():
    inputs()
    rng = np.random.default_rng(42)
    x = np.linspace(0,1,10001)
    error = 0.
    for i in range(36):
        a,b = rng.normal(size=(2,8))*.1
        g,u = rng.normal()*.01,(0. if i<6 else rng.random()*.05)
        t,val = choose(g,u,a,b,False)
        oracle = g*x-u*(x-.5)**2-.003*np.abs(a+x[:,None]*b).sum(1)
        assert 0<=t<=1 and val>=oracle.max()-1e-12
        error = max(error,float(val-oracle.max()))
        _,v = choose(g,u,a,b,True)
        assert abs(v-max(oracle[0],oracle[-1]))<1e-12
    r,active = book.roster('validation')
    s = pd.DataFrame(dict(gap=.003,uncertainty=.015),index=active.index)
    a = path(r,active,s,False)
    s.iloc[57:] = [-.11,.04]
    repeat = path(r,active,s,False)
    pd.testing.assert_frame_equal(a.iloc[:57],repeat.iloc[:57],check_exact=True)
    assert (a.loc[~active,'share']==0).all()
    x,y,days = arrays('train')
    assert y.shape==(473,) and x.shape==(473,774)
    assert days.min()==pd.Timestamp('2001-11-23') and days.max()==pd.Timestamp('2017-12-15')
    save(OUT/'ready.json',dict(grid_margin=error,prefix=True,days=len(days)))


if __name__=='__main__':
    hybrid_trial.run(sys.modules[__name__])


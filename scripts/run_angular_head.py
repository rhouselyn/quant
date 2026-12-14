"""Rebuild a direction layer from pre-head inputs without reading BCE as teacher."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

import angular_direction as kernel
import hybrid_guard_trial as trial
import hybrid_portfolio as book
import hybrid_scenarios as fixed
import independent_plan as portfolio
import run_mean_policy as prior
from hybrid_persistent import OUT,ROOT,save,read,sha

PROTOCOL = ROOT/'docs/research_20261214_angular_head_protocol.md'
NEEDS = prior.NEEDS
DEPS = [Path(m.__file__) for m in (kernel,portfolio,prior,prior.hybrid_trial)]
PACKAGES = prior.PACKAGES
ARMS = ('EDGE','HIT','DUAL')
PAIRS = [('EDGE','HIT'),('DUAL','EDGE'),('DUAL','HIT')]


def inputs():
    return book.locked(prior.BASE/'manifest.json',prior.ROSTER/'dates.json',
        *(prior.ROSTER/f'old_s{n}_data.npz' for n in prior.SEEDS),
        *(prior.VALID/f'val_{n}.pt' for n in prior.SEEDS))


def preflight():
    inputs()
    x,gap,days = prior.arrays('train')
    assert len(days)==len(gap)==len(x)==473 and days.max()==pd.Timestamp('2017-12-15')
    y = kernel.supervised(gap)
    annual = kernel.historical(x,y,days)
    fit = kernel.fit(x,y)
    v,parts = kernel.estimate(x,x,fit)
    np.testing.assert_allclose(y-v,fit['alpha'],atol=2.e-11,rtol=0)
    for share in kernel.targets(v).values():
        assert np.isin(share,[0.,.5,1.]).all()
    assert len(parts)==473 and set(kernel.targets(v))==set(ARMS)
    save(OUT/'angular.json',fit)
    save(OUT/'ready.json',dict(weeks=len(x),first=str(days.min().date()),last=str(days.max().date()),
        fit=sha(OUT/'angular.json'),annual=annual,paths=fixed.review.check()))
    print('training prefix, residual',len(days),fit['residual'],flush=True)


def design(phase,arms):
    assert sha(OUT/'angular.json')==read(OUT/'ready.json')['fit']
    rule = read(OUT/'angular.json')
    r,active = book.roster(phase)
    days = active.index[active]
    x,_,calendar = prior.arrays('train')
    assert calendar.max()<days.min()
    current,_,_ = prior.arrays(phase,days)
    estimates,parts = kernel.estimate(x,current,rule)
    small = kernel.estimate(x,current[:17],rule)
    for full,partial in zip((estimates,parts),small):
        np.testing.assert_array_equal(full[:17],partial)
    z = pd.DataFrame(index=days)
    for j,key in enumerate(('edge','hit')):
        z[key] = estimates[:,j]
        z[key+'_bias'] = rule['intercept'][j]
        for s,seed in enumerate(prior.SEEDS):
            for i,side in enumerate(('l','s')):
                z[f'{key}_{seed}_{side}'] = parts[:,s*2+i,j]
    return portfolio.allocate(phase,arms,r,active,kernel.targets(estimates),z)


def diagnose(arms,frames,w):
    return portfolio.report(arms,frames)


if __name__=='__main__':
    trial.run(sys.modules[__name__])

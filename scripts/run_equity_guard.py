"""High-water mark shadow book, with identical net risk via hedge or cash."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

import equity_guard as guard
import hybrid_guard_trial as trial
import hybrid_portfolio as book
import hybrid_scenarios as fixed
from hybrid_persistent import ROOT,OUT,save

PROTOCOL = ROOT/'docs/research_20261213_equity_guard_protocol.md'
DEPS = [Path(guard.__file__)]
NEEDS = []
ARMS = ('GUARD','RESERVE')
PAIRS = [('GUARD','RESERVE')]


def inputs():
    return fixed.parent(fixed.PRIOR,'candidate_paths',['BOUND_30'])


def shadow(phase):
    marks = pd.read_parquet(fixed.PRIOR/f'{phase}_BOUND_30.parquet',
                            columns=['time','nav','nav_missing20'])
    clocks = pd.read_parquet(book.frame_path(phase),columns=['date','decision_at']).drop_duplicates()
    cuts = clocks.set_index('date',verify_integrity=True).decision_at.sort_index()
    if phase=='test':
        cuts = cuts.loc[:'2026-10-09']
    assert len(cuts)==(153 if phase=='validation' else 295)
    return marks,cuts


def design(phase,arms):
    r,active,long,h = fixed.baskets(phase)
    marks,cuts = shadow(phase)
    assert active.index.equals(cuts.index)
    x = guard.state(marks,cuts)
    guard.audit(marks,cuts,x)
    targets = guard.exposure(x.drawdown,h)
    x['active'],x['long'],x['BOUND_hedge'] = active,long,h
    x = x.join(pd.DataFrame(targets,index=x.index))
    x['adverse_net'] = guard.exposure(x.adverse_drawdown,h)['net']
    plans = {k:x[[k+'_main',k+'_other']].rename(columns=lambda v:v[len(k)+1:]) for k in arms}
    frames = trial.combine(phase,arms,r,active,long,plans)
    frames['scenarios'] = x.rename_axis('date').reset_index()
    return frames


def diagnose(arms,frames,w):
    x = frames['scenarios'].set_index('date')
    on = x.trigger & x.active
    prev = on.shift(1,fill_value=False)
    d = dict(events=int(on.sum()),prior_only=int((prev&~on).sum()),
             zero_net=int((x.active&(x.net==0.)).sum()),
             changed_exits=int(((x.net-x.adverse_net).abs().gt(1.e-12)&x.active).sum()),
             net_mean=float(x.loc[x.active,'net'].mean()),
             max_observed_dd=float(x.drawdown.max()),attribution=[])
    for f,v in w.groupby('fee'):
        by = {k:g.set_index('date') for k,g in v.groupby('arm')}
        for arm in arms:
            u = by[arm].net-by['BOUND'].net
            assert u.index.equals(x.index)
            # Drift can carry a small fee difference past the first release, so retain the remainder.
            assert np.isfinite(u).all()
            total = 0.
            for name,mask in [('trigger',on),('release',prev&~on),('none',~(on|prev))]:
                part = u[mask]
                value = float(part.sum()*1e4/len(u))
                total += value
                d['attribution'].append(dict(arm=arm,fee=int(f),scope=name,weeks=len(part),
                    contribution=value,baseline_net=float(by['BOUND'].net[mask].sum()*1e4/len(u))))
            assert abs(total-u.mean()*1e4)<1.e-10
    return d


def preflight():
    inputs()
    marks,cuts = shadow('validation')
    result = guard.state(marks,cuts)
    n = guard.audit(marks,cuts,result)
    grid = np.arange(100)/100.
    for h in np.arange(26)/100.:
        plan = guard.exposure(grid,h)
        assert plan['net'][0]==1.-2*h
        np.testing.assert_array_equal(plan['net'][20:],0.)
    save(OUT/'ready.json',dict(prefix=n,grid=2600,paths=fixed.review.check()))


if __name__=='__main__':
    trial.run(sys.modules[__name__])

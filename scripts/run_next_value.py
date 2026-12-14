"""Allocate without fixed_5 using a cross-fitted continuation value over historical rosters."""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd

import continuation_value as policy
import hybrid_guard_trial as trial
import hybrid_portfolio as book
import hybrid_scenarios as fixed
import run_year_panel as parent
from hybrid_persistent import O,OUT,ROOT,read,save,sha

PROTOCOL = ROOT/'docs/research_20261214_next_value_protocol.md'
PARENT = O/'year_panel_v1/a001'
CANDIDATES = ('PLAN','SWITCH')
ARMS = (*CANDIDATES,'RETURN','NOW')
PAIRS = [('PLAN','SWITCH'),('PLAN','RETURN'),('PLAN','NOW'),('SWITCH','NOW')]
PACKAGES = parent.PACKAGES
NEEDS = [*parent.NEEDS,'year_panel_a001_report']
DEPS = [*parent.DEPS,Path(parent.__file__),Path(policy.__file__)]


def inputs():
    files = parent.inputs()
    archive = ROOT/'docs/evidence/20261213_year_panel'
    assert sha(PARENT/'summary.json')==sha(archive/'summary.json')==read(archive/'archive.json')['summary.json']
    files += book.locked(PARENT/'summary.json',PARENT/'validation_allocation.parquet',PARENT/'validation_weekly.parquet')
    for module in (parent,parent.old,parent.old.pair,parent.old.local):
        path = Path(module.__file__)
        frozen = PARENT/'source'/path.name
        assert sha(path)==sha(frozen)
        files.extend(book.locked(PARENT/'manifest.json',frozen))
    return files+[archive/'archive.json',archive/'summary.json']


def preflight():
    inputs()
    x,y = parent.old.memory()
    r,st,z = parent.old.pair.proxy()
    g,clock = parent.old.pair.segment(r,st,z,2011,2018)
    assert g.index[st.loc[g.index,'fit']].equals(x.index)
    np.testing.assert_allclose(g.loc[x.index,['long','short']],y,atol=1.e-14,rtol=0)
    assert pd.Timestamp(clock['latest'])<pd.Timestamp('2018-01-01',tz='Asia/Shanghai')
    values,eligible = policy.build(x,y,g)
    sample = policy.annual_weights(x,x.iloc[:12])
    d = parent.old.local.distances(x,x.iloc[:12],[9,4,4])
    for v,line in zip(sample,d):
        a = parent.model.panel(line,x.index.year)[1]
        np.testing.assert_allclose(a.mean(0),v,atol=1.e-12,rtol=0)
    rows = [(k,date,bool(eligible[j]),json.dumps(v.tolist(),separators=(',',':'),allow_nan=False))
            for k,frame in values.items() for j,(date,v) in enumerate(zip(x.index,frame))]
    path = OUT/'continuation.parquet'
    save(path,pd.DataFrame(rows,columns=['arm','date','valid','values']))
    save(OUT/'ready.json',dict(clock=clock,rows=len(x),usable=int(eligible.sum()),file=sha(path),
         memory=sha(parent.old.PREV/'memory.parquet'),path_tests=fixed.review.check()))
    print('eligible successors',eligible.sum(),flush=True)


def value_tables():
    meta = read(OUT/'ready.json')
    assert sha(OUT/'continuation.parquet')==meta['file']
    assert sha(parent.old.PREV/'memory.parquet')==meta['memory']
    x,y = parent.old.memory()
    f = pd.read_parquet(OUT/'continuation.parquet')
    tables = {}
    for k,g in f.groupby('arm',sort=False):
        assert list(g.date)==list(x.index)
        a = np.asarray([json.loads(v) for v in g['values']])
        assert a.shape==(len(x),101) and np.isfinite(a).all() and (a[~g.valid]==0.).all()
        tables[k] = a
    return x,y,tables


def predict(x,y,tables,z,baskets,arms):
    weights = policy.annual_weights(x,z)
    last = {k:{} for k in arms}
    rows = []
    for d,w,b in zip(z.index,weights,baskets,strict=True):
        for k in arms:
            last[k],info = policy.choose(b,last[k],y,w,x.index.year.to_numpy(),tables,k)
            rows.append(dict(date=d,arm=k,**info))
    return pd.DataFrame(rows)


def design(phase,arms):
    x,y,tables = value_tables()
    r,active = book.roster(phase)
    days = active.index[active]
    assert active.iloc[-len(days):].all() and x.index.max()<days.min()
    features = parent.old.pair.features(phase,r[book.KEY+['side']],days)
    assert x.columns.equals(features.columns)
    baskets = [{(s,k):w for s,k,w in v[['side','symbol','tail']].itertuples(index=False,name=None)}
               for d,v in r.groupby('date',sort=True) if active.at[d]]
    z = predict(x,y,tables,features,baskets,arms)
    test = predict(x,y,tables,features.iloc[:13],baskets[:13],arms)
    pd.testing.assert_frame_equal(test,z.iloc[:len(test)],check_exact=True)
    plans = [fixed.controls(phase)[0]]
    for k in arms:
        h = z[z.arm==k].set_index('date').short
        assert h.index.equals(days) and h.between(0,1).all()
        proposed = book.decision(k,active,1.-h.reindex(active.index,fill_value=0.),'tail')
        if k=='NOW':
            assert phase=='validation'
            saved = pd.read_parquet(PARENT/'validation_allocation.parquet')
            compare = saved[saved.arm=='AVERAGE'].assign(arm='NOW').reset_index(drop=True)
            pd.testing.assert_frame_equal(proposed,compare,check_exact=True)
        match = book.decision('MATCH_'+k,active,1.-h.mean(),'tail')
        np.testing.assert_allclose(match.short_target.sum(),proposed.short_target.sum(),rtol=0,atol=1.e-12)
        plans.extend([proposed,match])
    a = pd.concat(plans,ignore_index=True)
    targets = [book.orders(r,v).assign(arm=k) for k,v in a.groupby('arm',sort=False)]
    return dict(allocation=a,intents=pd.concat(targets,ignore_index=True),scenarios=z)


def diagnose(arms,frames,w):
    results = {}
    for k,v in frames['scenarios'].groupby('arm'):
        results[k] = dict(rows=len(v),any_short=int(v.short.gt(0).sum()),full_short=int(v.short.eq(1).sum()),
               mean_short=float(v.short.mean()),changed=int(v.short.ne(v.myopic).sum()),
               abs_change=float((v.short-v.myopic).abs().mean()),mean_next=float(v.future.mean()))
        if k=='NOW':
            saved = pd.read_parquet(PARENT/'validation_weekly.parquet')
            for fee,_ in book.COSTS:
                baseline = saved[saved.arm.eq('AVERAGE')&saved.fee.eq(fee)]
                results[k][str(fee)] = book.assert_same(w[w.arm.eq(k)&w.fee.eq(fee)],baseline)
    return results


if __name__=='__main__':
    trial.run(sys.modules[__name__])

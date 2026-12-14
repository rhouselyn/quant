"""Independent, matched-roster policy with explicitly weighted historical scenarios."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

import analogue_allocation as policy
import hybrid_portfolio as book
import hybrid_trial
import run_direct_policy as pair
from hybrid_persistent import ROOT, O, OUT, read, sha, save

PROTOCOL = ROOT/'docs/research_20261213_analogue_policy_protocol.md'
CANDIDATES = ('VISIBLE','MIX','VECTOR')
ARMS = (*CANDIDATES,'SWITCH','PRIOR','NO_FEE','EQUAL')
PACKAGES = ('scipy',)
NEEDS = [*pair.NEEDS,'legacy_extension_a001_verify','market_state_a002_report']
DEPS = [Path(m.__file__) for m in (policy,pair,pair.lp)]
CACHES = [O/'directional_2018'/f'features{suffix}.npz' for suffix in ('','_s43','_s44')]
ID = O/'bce_old_roster_vectors_v1/inputs.json'


def inputs():
    for p in CACHES:
        assert sha(p)==read(ID)[str(p)]
    return pair.inputs()+[ID,*CACHES]


def pool(data,r,days):
    calendar = pd.DatetimeIndex(data['dates'])
    stocks = pd.Index(data['symbols'])
    assert calendar.is_unique and calendar.is_monotonic_increasing and stocks.is_unique
    use = data['available']
    z = data['z']
    assert z.shape==(len(calendar),len(stocks),128) and z.shape[:2]==use.shape
    layers,counts = [],[]
    for side,width in ((1,20),(-1,10)):
        q = r.loc[r.side.eq(side)&r.date.isin(days),book.KEY].sort_values(book.KEY)
        assert q.groupby('date').size().reindex(days).eq(width).all()
        assert not q.duplicated().any() and days.is_monotonic_increasing
        i,j = calendar.get_indexer(q.date),stocks.get_indexer(q.symbol)
        ok = (i>=0)&(j>=0)
        ok[ok] = use[i[ok],j[ok]]
        subset = np.zeros((len(i),128))
        subset[ok] = z[i[ok],j[ok]]
        assert np.isfinite(subset).all()
        n = ok.reshape(len(days),width).sum(1)
        x = subset.reshape(len(days),width,128).sum(axis=1)/np.where(n,n,np.nan)[:,None]
        layers.append(x)
        counts.append(n)
    return np.hstack(layers),np.column_stack(counts)


def features(phase,r,days):
    panel = pair.features(phase,r[book.KEY+['side']],days)
    assert all(k.startswith('L_') for k in panel.columns[9:13])
    assert all(k.startswith('S_') for k in panel.columns[13:])
    layers,counts = [],None
    for p in CACHES:
        with np.load(p,allow_pickle=False) as data:
            block,n = pool(data,r,days)
        if counts is not None:
            np.testing.assert_array_equal(n,counts)
        counts = n
        layers.append(block)
    vec = np.hstack(layers)
    v = pd.DataFrame(vec,index=days,columns=['v'+str(i) for i in range(vec.shape[1])])
    v['n_long'],v['n_short'] = counts.T
    return panel.join(v)


def fit():
    r,st,z = pair.proxy()
    g,clock = pair.segment(r,st,z,2011,2018)
    ok = st.loc[g.index,'fit']
    days = g.index[ok]
    assert len(days)==355 and clock['valid']==len(days) and days.max()<pd.Timestamp('2018-01-01')
    x = features('train',r,days)
    panel = x.join(g[['long','short']]).rename_axis('date').reset_index()
    assert (panel[['long','short']]>-1.).all().all()
    save(OUT/'scenarios.parquet',panel)
    # A small self-contained, human-readable table of the outcomes behind every decision.
    save(OUT/'memory.parquet',panel[['date',*x.columns[:17],'n_long','n_short','long','short']])
    save(OUT/'fit.json',dict(clock=clock,training=len(days),scale=52,
            channels=list(x.columns[:17]),missing_slots=int((30-x.n_long-x.n_short).sum()),
            inputs={p:sha(OUT/p) for p in ['scenarios.parquet','memory.parquet']}))
    print('frozen',clock,'missing slots',int((30-x.n_long-x.n_short).sum()),flush=True)


def make(phase,arms):
    model = read(OUT/'fit.json')
    assert all(sha(OUT/k)==v for k,v in model['inputs'].items())
    bank = pd.read_parquet(OUT/'scenarios.parquet').set_index('date')
    y = bank[['long','short']].to_numpy()
    r,active = book.roster(phase)
    days = active.index[active]
    assert bank.index.max()<days.min()
    observed = features(phase,r,days)
    a,b = model['channels'],['v'+str(i) for i in range(768)]
    dv = policy.distances(bank[a],observed[a],[9,4,4])
    de = policy.distances(bank[b],observed[b],[128]*6)
    w = {k:np.stack([policy.kernel(x) for x in matrix]) for k,matrix in [('VISIBLE',dv),('VECTOR',de)]}
    w['MIX'] = (w['VISIBLE']+w['VECTOR'])*.5
    w['PRIOR'] = np.full_like(w['MIX'],1./len(bank))
    assert all(np.isfinite(t).all() for t in w.values())
    out = observed[[*a,'n_long','n_short']].copy()
    for key in CANDIDATES:
        moments,examples = zip(*(policy.describe(bank.index,y,u) for u in w[key]))
        stats = pd.DataFrame(moments,index=days).add_prefix(key+'_')
        out = out.join(stats)
        out[key+'_sources'] = [json.dumps(q,separators=(',',':'),allow_nan=False) for q in examples]
    frames = []
    for key in arms:
        weights = w[key] if key in w else w['MIX']
        kind = 'equal' if key=='EQUAL' else 'tail'
        previous,actions = {},[]
        for d,q in r.groupby('date',sort=True):
            if not active[d]:
                previous = {}
                continue
            own = {(s,k):v for s,k,v in q[['side','symbol',kind]].itertuples(index=False,name=None)}
            previous,diagnostics = policy.decide(own,previous,y,weights[len(actions)],
                switch=key=='SWITCH',fee=0. if key=='NO_FEE' else .003)
            actions.append(dict(date=d,**diagnostics))
        decisions = pd.DataFrame(actions).set_index('date')
        assert decisions.index.equals(days)
        out = out.join(decisions.add_prefix(key+'_'))
        frames.append(book.decision(key,active,decisions.share.reindex(active.index,fill_value=0.),kind))
    assert out.shape[1]<100 and len(out)==len(days)
    return pd.concat(frames,ignore_index=True),out.reindex(active.index).rename_axis('date').reset_index()


def preflight():
    inputs()
    assert abs(policy.kernel(np.arange(100)).sum()-1.)<1e-10
    np.testing.assert_allclose(policy.kernel(np.zeros(90)),1./90)
    legs = {(1,'x'):1.,(-1,'y'):1.}
    y = np.array([[.01,-.01],[.01,-.01]])
    result,diag = policy.decide(legs,{},y,[.5,.5])
    assert result=={(1,'x'):1.} and diag['turn']==1.
    _,diag = policy.decide(legs,result,-y,[.5,.5])
    assert diag['share']==0. and diag['turn']==2.
    r,st,z = pair.proxy()
    days = st.index[:22]
    with np.load(CACHES[0],allow_pickle=False) as data:
        v,n = pool(data,r,days)
        p,q = pool(data,r[r.date<=days[9]].iloc[::-1],days[:10])
        np.testing.assert_array_equal(v[:10],p)
        np.testing.assert_array_equal(n[:10],q)
    assert n.sum()>0
    save(OUT/'ready.json',dict(prefix=10,trade=True,matched=int(n.sum())))


if __name__=='__main__':
    hybrid_trial.run(sys.modules[__name__])

"""Compare all thirty-nine matched trials. No selection is permitted in this module."""
import numpy as np
import pandas as pd

import hybrid_portfolio as book
import run_daily_marks as marks

N = 39
METHODS = ('MEAN','MAJ','SHARE')
LIMITS = dict(bp=1.,annual_pp=1.,sharpe=.03,week_saved_pp=1.,mark_saved_pp=1.)


def fields(z):
    z = np.asarray(z,float)
    if z.ndim!=2 or z.shape[0]!=N or not np.isfinite(z).all():
        raise ValueError('all groups required')
    avg = z.mean(0)
    fraction = (z>0.).mean(0)
    return dict(MEAN=(avg,(avg>0.).astype(float)),MAJ=(fraction-.5,(fraction>.5).astype(float)),
                SHARE=(fraction-.5,fraction))


def measure(tape,paths,w,price,n):
    """Use the entire trade ledger up to this date, with no sale between the two subperiods."""
    g = w.iloc[:n]
    path = paths[paths.date<=g.date.iloc[-1]].reset_index(drop=True)
    nav = path.nav.to_numpy()
    assert path.node.iloc[-1]=='week' and path.date.iloc[-1]==g.date.iloc[-1]
    assert price.shape==(len(tape.dates),)
    np.testing.assert_allclose(path.loc[path.node.eq('week'),'nav'],np.cumprod(1.+price[:n]),
                               rtol=0.,atol=1.e-9)
    days = float(g.borrow_days.sum())
    change = price[:n]
    ann = float(np.expm1(np.log1p(change).sum()*365.2425/days))
    sr = float(change.mean()*np.sqrt(52.)/change.std(ddof=1))
    daily = float((1.-nav/np.maximum.accumulate(nav)).max())
    weekly = np.r_[1.,(1.+change).cumprod()]
    dd = float((1.-weekly/np.maximum.accumulate(weekly)).max())
    assert abs(marks.limits(path)['dd']-daily)<1.e-12 and daily+1.e-12>=dd
    return dict(cagr=ann,bp=float(change.mean()*1.e4),sharpe=sr,dd=dd,mark=daily)


def audit(phase,old,new,old_details):
    roster,active = book.roster(phase)
    t = book.Tape(pd.read_parquet(book.frame_path(phase)),active.index)
    assert old.shape==new.shape==(N,int(active.sum()))
    assert np.isfinite(old).all() and np.isfinite(new).all()
    def held(q):
        return t.dense(book.orders(roster,book.decision('isolate',active,q)))
    data = marks.market(t)
    full = [held(0.),held(1.)]
    paths = [marks.paths(t,data,h*t.fill) for h in full]
    base = old_details.set_index(['init','weeks','fee'],verify_integrity=True)
    rows = []
    common = {}
    for k in range(N):
        stats = {}
        signs = []
        for leg,outputs in [('old',old),('new',new)]:
            z = np.zeros(len(active),bool)
            z[active.to_numpy()] = outputs[k]>0.
            signs.append(z)
            token = np.packbits(z).tobytes()
            if token not in common:
                target = np.where(z[:,None,None],full[1],full[0])
                trail = [paths[int(a)][i] for i,a in enumerate(z)]
                common[token] = {}
                if k<3:
                    np.testing.assert_array_equal(target,held(z))
                    independent = marks.paths(t,data,target*t.fill)
                    for a,b in zip(trail,independent,strict=True):
                        assert a[0].equals(b[0])
                        np.testing.assert_array_equal(a[2],b[2])
                for f,b in book.COSTS:
                    w = t.replay(target,f,b)
                    path = marks.account(t,trail,w)
                    for n in ([153] if phase=='validation' else [295,255]):
                        common[token][n,f] = measure(t,path,w,w.net.to_numpy(),n)
            stats[leg] = common[token]
        for (n,f),a in stats['old'].items():
            b = stats['new'][n,f]
            ref = base.loc[(k+1,n,f)]
            for col in ('bp','cagr','sharpe','dd'):
                np.testing.assert_allclose(a[col],ref[col],rtol=0,atol=1.e-10)
            gaps = dict(bp=b['bp']-a['bp'],annual_pp=100.*(b['cagr']-a['cagr']),
                     sharpe=b['sharpe']-a['sharpe'],week_saved_pp=100.*(a['dd']-b['dd']),
                     mark_saved_pp=100.*(a['mark']-b['mark']))
            rows.append(dict(init=k+1,weeks=n,fee=f,changes=int(np.sum(signs[0][:n]!=signs[1][:n])),
                             **{'old_'+u:x for u,x in a.items()},**{'new_'+u:x for u,x in b.items()},
                             **gaps,within=within(gaps)))
    return pd.DataFrame(rows)


def within(row):
    return bool(all(row[k]>=-limit-1.e-10 for k,limit in LIMITS.items()))


def aggregate(tab):
    aligned = set(range(1,N+1))
    results = {}
    seen = False
    for weeks,w in tab.groupby('weeks'):
        both = set(range(1,N+1))
        groups = {}
        for f,a in w.groupby('fee'):
            assert len(a)==N and sorted(a.init)==list(range(1,N+1))
            assert (a.apply(within,axis=1)==a.within).all()
            both.intersection_update(a.loc[a.within,'init'])
            cols = ['changes',*LIMITS]+[k for k in a if k.startswith(('old_','new_'))]
            groups[str(f)] = {stat:{c:float(a[c].quantile(p)) for c in cols}
                              for stat,p in [('q05',.05),('median',.5),('q95',.95)]}
        assert set(groups)=={'10','30'}
        stable = len(both)>=26 and all(within(q['median']) for q in groups.values())
        aligned.intersection_update(both)
        seen = True
        results[str(weeks)] = dict(same=sorted(map(int,both)),stable=stable,groups=groups)
    if not seen or set(results)!={'153','255','295'}:
        raise ValueError('require all periods')
    return dict(periods=results,all_windows=sorted(map(int,aligned)),
                stable=all(q['stable'] for q in results.values()))

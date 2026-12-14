"""Measure break-even compound growth and the sensitivity to single calendar years."""
import numpy as np
import pandas as pd
import hybrid_scenarios as fixed
import implementation_friction as friction


def growth_limits(pricer,fee,ref,sizes):
    """Incremental fee at which log wealth equals the unchanged benchmark."""
    goal = np.cumsum(np.log1p(ref))
    curve = np.cumsum(np.log1p(pricer.price(fee+np.arange(51))),axis=0)
    result,brackets = {},{}
    for n in sizes:
        y = curve[n-1]-goal[n-1]
        assert np.all(np.diff(y)<0.)
        if y[0]<=1.e-12:
            result[n] = 0.
        elif y[-1]>0.:
            result[n] = None
        else:
            j = int(np.flatnonzero(y<=0.)[0])
            brackets[n] = [j-1.,float(j)]
    if brackets:
        for _ in range(18):
            mids = np.array([np.mean(v) for v in brackets.values()])
            reprice = np.cumsum(np.log1p(pricer.price(fee+mids)),axis=0)
            for i,(n,b) in enumerate(brackets.items()):
                b[0 if reprice[n-1,i]>goal[n-1] else 1] = float(mids[i])
        result.update({n:float(np.mean(v)) for n,v in brackets.items()})
    return result


def prices(t,targets,fee,rate,weekly):
    sizes = [153] if len(t.dates)==153 else [295,302]
    ref = weekly[weekly.arm.eq('BASE')&weekly.fee.eq(fee)].net.to_numpy()
    a = pd.DataFrame(friction.sensitivity(t,targets,fee,rate,weekly))
    for k,x in targets.items():
        c = friction.Drift.prepare(t,x,rate)
        limits = growth_limits(c,fee,ref,sizes)
        for n,r in limits.items():
            a.loc[(a.arm==k)&(a.weeks==n),'growth_threshold'] = r
            if r and r<=50:
                check = t.replay(x,fee+r,rate).net.to_numpy()[:n]
                assert abs(np.log1p(check).sum()-np.log1p(ref[:n]).sum())<5.e-7
    return a


def omissions(w,paths,fee,n):
    """Splice complete weekly paths after removing dates. No change to trading decisions."""
    by = w[w.fee==fee].pivot(index='date',columns='arm',values='net')
    clock = w[(w.fee==fee)&(w.arm=='BASE')].set_index('date')
    dates = clock.index
    assert by.index.equals(dates)
    lengths = (clock.exit_at-clock.entry_at).dt.total_seconds().to_numpy()/86400.
    prior = fixed.review.pairs
    x = {k:fixed.review.blocks(g,dates) for k,g in paths.items()}
    rows = []
    for year in [0,*sorted(set(dates[:n].year))]:
        keep = np.flatnonzero(dates[:n].year!=year)
        ref = None
        for name in ['BASE',*[k for k in by.columns if k!='BASE']]:
            values = by[name].to_numpy()[keep]
            stats = prior.statistics(values[None,:],lengths[keep][None,:])[0]
            mark = fixed.review.rollup(x[name],keep[None,:])[0]
            if ref is None:
                ref,reference = stats,mark
            rows.append(dict(weeks=n,fee=fee,arm=name,removed=year,kept=len(keep),
                cagr=stats[0],bp=stats[1],sharpe=stats[2],dd=stats[3],mark=mark,
                mark_saved_pp=(reference-mark)*100.,**dict(zip(('annual_pp','delta_bp','delta_sharpe','dd_saved_pp'),
                                               prior.diff(stats,ref),strict=True))))
    return pd.DataFrame(rows)


def contribution(w,ds,fee,account,n):
    frame = w[w.fee==fee].pivot(index='date',columns='arm',values='net').iloc[:n]
    q = ds[ds.arm==account].set_index('date').reindex(frame.index)
    assert not q.active.isna().any()
    diff = frame[account]-frame.JOINT
    added = q.extra.fillna(0.)>1.e-12
    ordered = diff[added]
    g = frame[account]
    base = frame.BASE
    growth = np.log1p(g)-np.log1p(base)
    combined = dict(fee=fee,weeks=n,arm=account,protected=int(q.hedge.gt(0).sum()),
        events=int(added.sum()),mean=float(q.hedge.mean()),benefit=int((ordered>0).sum()),
        on_change_bp=float(ordered.sum()*10000),rest_bp=float(diff[~added].sum()*10000),
        vs_joint=float(diff.mean()*10000),vs_base=float((g-base).mean()*10000),
        relative_log_bp=float(growth.mean()*10000),
        volatility_effect_bp=float((growth-(g-base)).mean()*10000))
    if len(ordered):
        combined.update(best_date=str(ordered.idxmax().date()),worst_date=str(ordered.idxmin().date()),
                        best_bp=float(ordered.max()*10000),worst_bp=float(ordered.min()*10000))
    return combined

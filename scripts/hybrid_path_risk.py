"""Daily risk and paired paths for frozen hybrid books. Never changes trades."""
from pathlib import Path

import numpy as np
import pandas as pd

import hybrid_portfolio as book
import run_daily_marks as marks
import run_paired_risk as pairs
from hybrid_persistent import O, OUT, ROOT, read, sha, save, cached

DAILY = O/'daily_marks_v1/a001'
PAIRED = O/'paired_risk_v1/a001'


def source_files():
    files = marks.inputs()+pairs.inputs()
    for tag,source,module in [('daily_marks',DAILY,marks),('paired_risk',PAIRED,pairs)]:
        ref = source/'source'/Path(module.__file__).name
        assert sha(Path(module.__file__))==sha(ref)
        files+=book.locked(source/'manifest.json',ref)
        archive = ROOT/'docs/evidence'/('20261213_'+tag)
        assert sha(archive/'summary.json')==sha(source/'summary.json')==read(archive/'archive.json')['summary.json']
        files += [source/'summary.json',archive/'summary.json',archive/'archive.json']
    files+=book.locked(DAILY/'summary.json',*[DAILY/f'{p}_{arm}_{fee}.parquet' for p in pairs.PHASES
                                             for arm in ('BASE','TAIL') for fee,_ in book.COSTS])
    return files


def rollup(parts,indices):
    """Each block is a weekly path relative to capital before trading.

    For any trough, the preceding peak is either within its week or before it.
    The former gives the internal drawdown. The latter only needs weekly extremes.
    """
    lo,hi,end,intra = parts.T
    start = np.zeros(indices.shape)
    start[:,1:] = np.cumsum(np.log(end[indices[:,:-1]]),axis=1)
    peak = np.zeros_like(start)
    peak[:,1:] = np.maximum.accumulate(start[:,:-1]+np.log(hi[indices[:,:-1]]),axis=1)
    cross = -np.expm1(np.min(start+np.log(lo[indices])-peak,axis=1))
    return np.maximum(cross,intra[indices].max(axis=1))


def collapse(paths):
    rows = []
    for x in paths:
        assert x[0]==1 and (x>0).all()
        rows.append((x.min(),x.max(),x[-1],np.max(1-x/np.maximum.accumulate(x))))
    return np.asarray(rows)


def blocks(daily,dates):
    paths = []
    previous = 1.
    for d,x in daily.groupby('date',sort=False):
        assert d==dates[len(paths)] and x.node.iloc[-1]=='week'
        values = np.r_[1.,x.nav.to_numpy()/previous]
        paths.append(values)
        previous = x.nav.iloc[-1]
    assert len(dates)==len(paths)
    small = collapse(paths)
    samples = np.vstack([np.arange(len(dates)), pairs.blocks(len(dates),8)[:3]])
    manual = []
    for idx in samples:
        path = [1.]
        for week in idx:
            path.extend((path[-1]*paths[week][1:]).tolist())
        manual.append(float(np.max(1-np.asarray(path)/np.maximum.accumulate(path))))
    np.testing.assert_allclose(rollup(small,samples),manual,rtol=0,atol=1e-11)
    return small


def check():
    x = [np.array(a) for a in ([1.,1.1,.6,1.02],[1.,.9,1.7,.98],[1.,.3,.75],[1.,1.,1.4])]
    b = collapse(x)
    idx = np.indices([len(x)]*4).reshape(4,-1).T
    direct = []
    for row in idx:
        y = [1.]
        for i in row:
            y.extend(y[-1]*x[i])
        direct.append(np.max(1-np.asarray(y)/np.maximum.accumulate(y)))
    np.testing.assert_allclose(rollup(b,idx),direct,atol=1e-12,rtol=0)
    return len(idx)

def one(phase,arm,t,market_data,intent,ledger):
    target = t.dense(intent)
    details = marks.paths(t,market_data,target*t.fill)
    checks = dict(entry_missing=sum(x[3] for x in details),asset_error=max(x[4] for x in details))
    parts,rows = {},[]
    for fee,rate in book.COSTS:
        old = ledger[(ledger.arm==arm)&(ledger.fee==fee)]
        weekly = t.replay(target,fee,rate)
        checks[f'fee_{fee}'] = book.assert_same(weekly,old)
        stressed = t.replay(target,fee,rate,penalty=.2)
        np.testing.assert_allclose(stressed.net,old.net_missing20,atol=1e-12,rtol=0)
        def make():
            base = marks.account(t,details,weekly)
            stress = marks.account(t,details,stressed)
            assert base.time.equals(stress.time)
            return base.assign(nav_missing20=stress.nav)
        path = OUT/f'{phase}_{arm}_{fee}.parquet'
        daily = cached(path,make)
        if arm in ('BASE','TAIL'):
            original = pd.read_parquet(DAILY/path.name)
            pd.testing.assert_frame_equal(original,daily,check_exact=True)
        assert int(daily.node.eq('close').sum())==len(market_data[0])-1
        parts[arm,fee] = blocks(daily,t.dates)
        np.testing.assert_allclose(parts[arm,fee][:,2]-1,weekly.net,atol=1e-12,rtol=0)
        for alternate,w in ((False,weekly),(True,stressed)):
            v = daily if not alternate else daily.assign(nav=daily.nav_missing20)
            results = marks.summaries(w,v)
            if not alternate:
                assert abs(rollup(parts[arm,fee],np.arange(len(t.dates))[None,:])[0]-results[0]['dd'])<1e-12
            rows.extend(dict(arm=arm,fee=fee,phase=phase,stress=alternate,**r) for r in results)
    print('daily',phase,arm,checks,flush=True)
    return rows,parts,checks


def matrix(ledger,metrics):
    prior = {(k['arm'],k['fee']):k for k in metrics if k['period']=='all'}
    assert not ledger.duplicated(['date','arm','fee']).any()
    np.testing.assert_allclose(ledger.net,ledger.gross_ret-ledger.trading_cost-ledger.borrow_cost,
                               atol=1e-12,rtol=0)
    dates = ledger[['date','entry_at','exit_at']].drop_duplicates().sort_values('date')
    assert dates.date.is_unique and len(dates) in (153,295)
    np.testing.assert_array_equal(dates.exit_at.iloc[:-1],dates.entry_at.iloc[1:])
    days = (dates.exit_at-dates.entry_at).dt.total_seconds().to_numpy()/86400
    frame = ledger.pivot(index='date',columns=['arm','fee'],values='net').sort_index()
    assert list(frame.index)==list(dates.date) and frame.notna().all().all()
    assert set(frame.columns)==set(prior)
    for k in frame:
        exact = pairs.statistics(frame[k].to_numpy()[None,:],days[None,:])[0]
        np.testing.assert_allclose(exact,[prior[k][name] for name in pairs.BASIC],atol=1e-12,rtol=0)
    return frame,days,prior


def sample(parts,frame,days,prior,length,comparisons):
    indices = pairs.blocks(len(days),length)
    samples = {k:pairs.statistics(frame[k].to_numpy()[indices],days[indices]) for k in frame}
    risk = {k:rollup(parts[k],indices) for k in frame}
    for k in risk:
        assert np.all(risk[k]>=samples[k][:,3]-1e-10)
    result = []
    for arm,base in comparisons:
        joint,extended = np.ones((2,len(indices)),bool)
        for tier,_ in book.COSTS:
            x = pairs.diff(samples[arm,tier],samples[base,tier])
            joint &= (x>1e-10).all(1)
            extended &= (risk[arm,tier]<risk[base,tier]-1e-12)
        for tier,_ in book.COSTS:
            x = pairs.diff(samples[arm,tier],samples[base,tier])
            lo,hi = np.quantile(x,[.025,.975],axis=0)
            a,b = prior[arm,tier],prior[base,tier]
            exact = pairs.diff(np.array([a[k] for k in pairs.BASIC]),np.array([b[k] for k in pairs.BASIC]))
            if length==8 and base in ('BASE','TAIL'):
                np.testing.assert_allclose([lo[1],hi[1]],a['ci' if base=='BASE' else 'tail_ci'],atol=1e-10,rtol=0)
            savings = (risk[base,tier]-risk[arm,tier])*100.
            mlo,mhi = np.quantile(savings,[.025,.975])
            single = np.arange(len(days))[None,:]
            observed = (rollup(parts[base,tier],single)[0]-rollup(parts[arm,tier],single)[0])*100.
            row = dict(arm=arm,base=base,fee=tier,length=length,joint=float(joint.mean()),
                       joint_daily=float((joint&extended).mean()),individual=float((x>1e-10).all(1).mean()),
                       mark_saved_pp=observed,mark_saved_pp_lower=mlo,mark_saved_pp_upper=mhi)
            for j,k in enumerate(pairs.GAPS):
                row.update({k:exact[j],k+'_lower':lo[j],k+'_upper':hi[j]})
            result.append(row)
    return pd.DataFrame(result)

def leave_out(frame,days,comparisons):
    dates = frame.index
    data = []
    for year in sorted(dates.year.unique()):
        mask = dates.year!=year
        path = {k:pairs.statistics(frame.loc[mask,k].to_numpy()[None,:],days[mask][None,:])[0] for k in frame}
        for arm,base in comparisons:
            for tier,_ in book.COSTS:
                d = pairs.diff(path[arm,tier],path[base,tier])
                data.append(dict(year=int(year),weeks=int(mask.sum()),arm=arm,base=base,fee=tier,
                                 **dict(zip(pairs.GAPS,d))))
    return pd.DataFrame(data)


def analyze(phase,ledger,metrics,intents,comparisons):
    frame,days,prior = matrix(ledger,metrics)
    tape = book.Tape(pd.read_parquet(book.frame_path(phase)),frame.index)
    prices = marks.market(tape)
    paths,parts,errors = [],{},{}
    for arm,intent in intents.items():
        rows,b,checks = one(phase,arm,tape,prices,intent,ledger)
        paths.extend(rows)
        parts.update(b)
        errors[arm] = checks
    assert set(parts)==set(frame.columns)
    rows = []
    for length in pairs.STRIDES:
        path = OUT/f'{phase}_{length}.parquet'
        rows.append(cached(path,lambda:sample(parts,frame,days,prior,length,comparisons)))
        print('sampled',phase,length,flush=True)
    bands = pd.concat(rows,ignore_index=True).assign(phase=phase)
    assert len(bands)==len(pairs.STRIDES)*2*len(comparisons)
    assert (bands.joint_daily<=bands.joint).all()
    save(OUT/f'{phase}_intervals.parquet',bands)
    save(OUT/f'{phase}_years.parquet',leave_out(frame,days,comparisons).assign(phase=phase))
    return dict(paths=paths,checks=errors)


def collect(phases=('validation','test')):
    g = [read(OUT/f'{p}.json') for p in phases]
    paths = [v for data in g for v in data['paths']]
    checks = {p:v['checks'] for p,v in zip(phases,g)}
    def load(field):
        return pd.concat([pd.read_parquet(OUT/f'{p}_{field}.parquet') for p in phases]).to_dict('records')
    return dict(paths=paths,checks=checks,intervals=load('intervals'),years=load('years'))


def deps():
    return [Path(x.__file__) for x in (book,marks,pairs,marks.factorial)]+[book.PARENT,Path(__file__)]


"""Run a conditional locate-availability test. All original orders are fixed before repricing."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

import borrow_sensitivity as test
import continuation_account as accounts
import hybrid_portfolio as book
import hybrid_scenarios as fixed
import run_daily_marks as marks
from hybrid_persistent import ROOT,OUT,O,publish,read,save,sha

PROTOCOL = ROOT/'docs/research_20261214_borrow_stress_protocol.md'
NET = O/'net_exposure_v1/a001'
ORIGINAL = ('BASE','TAIL','BUDGET','JOINT','TREND','SCALED')
END = accounts.END[302]
source = accounts.run


def design():
    spec = read(source('candidate_extension')/'summary.json')['spec']
    paths = {k:NET for k in ORIGINAL}
    if spec['head']:
        paths[spec['head']] = source('matched_loss')
    if spec['extra']:
        paths.update({k:source('matched_portfolio') for k in spec['extra']})
    assert set(paths)<=set(spec['arms'])
    return paths,spec


def material():
    paths,spec = design()
    files = fixed.inputs()+book.sources('validation')+fixed.parent(NET,'net_exposure',['intents','weekly'])
    files+=accounts.signed('candidate_extension',['execution.parquet','continuous_weekly.parquet'])
    files+=accounts.signed('december_lock',['sealed/targets.parquet','locked.json'])
    files+=accounts.signed('q1_december',data=True)
    needs = [*fixed.NEEDS,'net_exposure_a001_report']
    names = ['candidate_extension','december_lock']
    for k in ['matched_loss','matched_portfolio']:
        if any(p.parent.name==k+'_v1' for p in paths.values()):
            names.append(k)
            files+=accounts.signed(k,['validation_intents.parquet','validation_weekly.parquet'])
    for k in names:
        needs += [k+'_'+source(k).name+'_report']
    files.append(ROOT/'docs/research_20261214_candidate_extension_results.md')
    return spec,list(dict.fromkeys(files)),list(dict.fromkeys(needs))


def existing(phase):
    stems,spec = design()
    if phase=='validation':
        def validation_data(name):
            frames = []
            for folder in sorted(set(stems.values())):
                names = [k for k,p in stems.items() if p==folder]
                frame = pd.read_parquet(folder/f'validation_{name}.parquet',filters=[('arm','in',names)])
                assert set(frame.arm)==set(names)
                frames.append(frame)
            return pd.concat(frames,ignore_index=True)
        weekly = validation_data('weekly')
        g = validation_data('intents')
        raw = pd.read_parquet(book.frame_path('validation'))
        n = 153
    else:
        assert phase=='continuous'
        n = 302
        order_path = source('december_lock')/'sealed/targets.parquet'
        g = pd.read_parquet(order_path,filters=[('date','<=',END),('arm','in',list(stems))])
        raw = pd.read_parquet(source('candidate_extension')/'execution.parquet')
        weekly = pd.read_parquet(source('candidate_extension')/'continuous_weekly.parquet',
                                 filters=[('arm','in',list(stems))])
        assert g.date.max()==raw.date.max()==weekly.date.max()==END
        marks.RAW,marks.HFQ = (source('q1_december')/f for f in ['raw.parquet','hfq.parquet'])
    dates = pd.DatetimeIndex(sorted(weekly.date.unique()))
    t = book.Tape(raw,dates)
    assert len(dates)==n and set(g.arm)==set(stems)==set(weekly.arm)
    g = g.loc[g.target>0.,['arm','date','symbol','side','target']]
    q = g.groupby(['arm','date']).target.sum().unstack().reindex(columns=dates,fill_value=0.).fillna(0.)
    assert len(q)==len(stems)
    target = np.ones(n)
    if phase=='validation':
        target[:13] = 0.
    np.testing.assert_allclose(q,np.broadcast_to(target,q.shape),atol=1.e-12,rtol=0.)
    assert not g.duplicated(['arm','date','side','symbol']).any()
    return t,g,weekly


def ready():
    spec,files,_ = material()
    q = {p:len(existing(p)[1]) for p in ('validation','continuous')}
    save(OUT/'ready.json',dict(spec=spec,holdings=q,inputs=len(files),replay=fixed.review.check()))


def sparse(subset,raw,fee,annual):
    # Absent weeks, including the 13 initial cash weeks, must remain in the independent ledger.
    day = raw[['date','entry_at','exit_at','borrow_days']].drop_duplicates().sort_values('date')
    held = subset.merge(raw,on=book.KEY,validate='many_to_one',how='left')
    assert held.entry_at.notna().all()
    by_date = {d:f for d,f in held.groupby('date')}
    previous = {}
    result = []
    for record in day.itertuples():
        book_now = {}
        for r in by_date.get(record.date,subset.iloc[:0]).itertuples():
            if (r.side==1 and r.long_entry) or (r.side==-1 and r.short_entry):
                q = r.long_r if r.side==1 else r.short_r
                book_now[r.symbol,r.side] = (r.target,q if np.isfinite(q) else 0.)
        gross = sum(w*r*k[1] for k,(w,r) in book_now.items())
        turnover = sum(abs(previous.get(k,0.)-book_now.get(k,(0.,))[0]) for k in sorted(set(previous)|set(book_now)))
        long,short = [sum(w for k,(w,r) in book_now.items() if k[1]==s) for s in [1,-1]]
        paid = fee*turnover/1.e4
        borrow = short*annual*record.borrow_days/365.
        net = gross-borrow-paid
        result.append(dict(date=record.date,long_w=long,short_w=short,net=net,turnover=turnover,
                           gross_ret=gross,borrow_cost=borrow,trading_cost=paid))
        previous = {k:w*(1.+r)/(1.+net) for k,(w,r) in book_now.items()}
    return pd.DataFrame(result)


def replay(phase):
    t,g,original = existing(phase)
    data = marks.market(t)
    root = OUT/'ledger'
    root.mkdir(exist_ok=True)
    cases,checks,hashes = [],[],{}
    for arm,subset in g.groupby('arm'):
        for pct in test.FRACTIONS:
            adjusted = test.constrained(subset,pct)
            target = t.dense(adjusted)
            tracks = marks.paths(t,data,target*t.fill)
            dest = root/f'{phase}_{arm}_{pct}.parquet'
            fees = []
            for f,annual in book.COSTS:
                week = t.replay(target,f,annual)
                stress = t.replay(target,f,annual,penalty=.20)
                ref = original[(original.arm==arm)&(original.fee==f)]
                assert list(ref.date)==list(week.date)
                np.testing.assert_allclose(week.long_w,ref.long_w,atol=1.e-12,rtol=0.)
                np.testing.assert_allclose(week.short_w,ref.short_w*pct/100.,atol=1.e-12,rtol=0.)
                if pct==100:
                    checks.append(book.assert_same(week,ref))
                    np.testing.assert_allclose(stress.net,ref.net_missing20,atol=1.e-12,rtol=0.)
                if pct==50:
                    checks.append(book.assert_same(week,sparse(adjusted,t.raw,f,annual)))
                if pct==0:
                    assert not week.short_w.any() and not week.borrow_cost.any() and not target[:,1].any()
                week = week.assign(net_missing20=stress.net,fee=f,arm=arm,percent=pct)
                v = marks.account(t,tracks,week)
                fees.append(week)
                for n in ([153] if phase=='validation' else [295,302]):
                    w = week.iloc[:n]
                    z = v[v.date<=w.date.iloc[-1]]
                    risk = marks.limits(z)
                    metrics = book.metrics(w)
                    assert n==metrics['weeks'] and risk['dd']+1.e-10>=metrics['dd']
                    cases.append(dict(n=n,arm=arm,fee=f,percent=pct,**metrics,mark=risk['dd'],
                      trade_bp=float(w.trading_cost.mean()*1.e4),borrow_bp=float(w.borrow_cost.mean()*1.e4),
                      gross_bp=float(w.gross_ret.mean()*1.e4),peak=risk['peak'],trough=risk['trough']))
            save(dest,pd.concat(fees,ignore_index=True))
            hashes[dest.name] = sha(dest)
            print(phase,arm,pct,'repriced',flush=True)
    save(OUT/f'{phase}.json',dict(rows=cases,checks=checks,ledger=hashes))


def report():
    tables,checks,files = [],{},{}
    count = len(design()[0])
    for phase in ('validation','continuous'):
        receipt = read(OUT/f'{phase}.json')
        assert len(receipt['ledger'])==count*5 and len(receipt['checks'])==count*4
        checks[phase] = max(receipt['checks'])
        observed = {}
        for key,digest in receipt['ledger'].items():
            file = OUT/'ledger'/key
            assert sha(file)==digest
            files['ledger/'+key] = digest
            data = pd.read_parquet(file)
            for k,g in data.groupby(['arm','fee','percent']):
                assert g.date.is_unique and g.date.is_monotonic_increasing
                np.testing.assert_allclose(g.net,g.gross_ret-g.trading_cost-g.borrow_cost,rtol=0,atol=1.e-12)
                observed[k] = g.net.to_numpy()
        for n in ([153] if phase=='validation' else [295,302]):
            dates = book.blocks(n)
            for a in (row for row in receipt['rows'] if row['n']==n):
                arm,fee,pct = (a[k] for k in ['arm','fee','percent'])
                own = observed[arm,fee,pct][:n]
                assert abs(own.mean()*1e4-a['bp'])<1.e-10
                ref = observed['BASE',fee,pct][:n]
                full = observed[arm,fee,100][:n]
                for name,y in [('base',ref),('own',full)]:
                    for k,v in test.difference(own,y,dates).items():
                        a[name+'_'+k] = v
                tables.append(a)
    assert len(tables)==count*30
    frame = pd.DataFrame(tables)
    assert not frame.duplicated(['arm','n','fee','percent']).any()
    assert frame.loc[frame.percent.eq(100),'own_point'].abs().max()==0.
    assert frame.loc[frame.arm.eq('BASE'),'base_point'].abs().max()==0.
    save(OUT/'cases.parquet',frame)
    for p in ['ready.json','validation.json','continuous.json','cases.parquet']:
        files[p] = sha(OUT/p)
    gates = test.compare(tables)
    save(OUT/'summary.json',dict(accounts=count,checks=checks,cases=len(tables),judgments=gates,files=files,
            design=read(OUT/'ready.json')['spec']))
    print(len(tables),'variants verified',flush=True)


if __name__=='__main__':
    task = sys.argv[1]
    if task=='publish':
        _,paths,deps = material()
        steps = dict(preflight=['ready.json'],validation=['validation.json'],continuous=['continuous.json'],
                     report=['cases.parquet','summary.json'])
        publish(Path(__file__),sys.argv[2],lambda:paths,steps,deps,protocol=PROTOCOL,
                deps=fixed.deps()+[Path(m.__file__) for m in (accounts,test)])
    elif task in ('validation','continuous'):
        replay(task)
    else:
        dict(preflight=ready,report=report)[task]()

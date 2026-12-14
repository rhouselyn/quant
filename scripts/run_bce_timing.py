"""Frozen-head audit on identical, tradable baskets with exact conditional path repricing."""
import math
from pathlib import Path
import sys
import numpy as np
import pandas as pd

import hybrid_portfolio as book
import hybrid_scenarios as fixed
import legacy_direction as legacy
import run_sleeve_factorial as source
import timing_placebos as null
from hybrid_persistent import OUT,ROOT,save,read,sha,cached,publish

PROTOCOL = ROOT/'docs/research_20261214_bce_timing_protocol.md'
SOURCE = fixed.review.pairs.ORIGIN
FAMILIES = ('BASE','TAIL','T2','TAIL_T2','P6_CHECK')
REFS = {k:SOURCE for k in FAMILIES[:-1]}
ARMS = ('OLD','LAG1','LAG5','LONG','SHORT','HALF','RATE','YEAR')
MEMBERS = ('S42','S43','S44','NO42','NO43','NO44','FLIP','VOTE')
RANDOM = 10000


def inputs():
    files = fixed.inputs()+source.inputs()+legacy.inputs()
    for phase in fixed.PHASES:
        files += book.locked(book.BENCH/'manifest.json',book.frame_path(phase).with_name('ranks.parquet'))
    return files


def baskets(phase):
    (base,alt),active = source.rosters(phase)
    src = pd.read_parquet(book.frame_path(phase).with_name('ranks.parquet'),
                          filters=[('side','=','long'),('long_n','=',0)])
    p = src[src.date.isin(active.index)].sort_values(['date','mean_rank','symbol'])
    top = p.groupby('date').head(20)[book.KEY].assign(equal=.05,tail=.05,side=1)
    bottom = base[base.side==-1][book.KEY+['equal','tail','side']]
    both = pd.concat([top,bottom],ignore_index=True).sort_values(book.KEY+['side'])
    assert not both.duplicated(book.KEY+['side']).any()
    assert top.groupby('date').size().reindex(active.index).eq(20).all()
    return dict(BASE=base,TAIL=base,T2=alt,TAIL_T2=alt,P6_CHECK=both),active


def plans(results):
    direction = results.long.astype(float)
    rate = direction.shift(1).rolling(52,min_periods=1).mean().fillna(.5)
    z = dict(OLD=direction,LONG=1.,SHORT=0.,HALF=.5,RATE=rate,
             YEAR=direction.groupby(direction.index.year).transform('mean'))
    for lag in (1,5):
        z['LAG'+str(lag)] = direction.shift(lag,fill_value=1.)
    z.update(FLIP=1.-direction,VOTE=results.vote.astype(float))
    for s in legacy.MEMBERS:
        z[f'S{s}'] = results[f'z{s}'].gt(0.).astype(float)
        cols = [f'z{i}' for i in legacy.MEMBERS if i!=s]
        z[f'NO{s}'] = results[cols].mean(1).gt(0.).astype(float)
    return pd.DataFrame(z,index=direction.index)


def label(family,mode):
    return family if mode=='OLD' else family+'__'+mode


def design(phase,families):
    rosters,active = baskets(phase)
    q = legacy.signals(phase,active)
    variants = plans(q)
    assert set(variants)==set(ARMS+MEMBERS) and variants.notna().all().all()
    orders,allocations = [],[]
    for family in families:
        r = rosters[family]
        for k in ARMS+(MEMBERS if family=='BASE' else ()):
            arm = label(family,k)
            plan = book.decision(arm,active,variants[k].reindex(active.index,fill_value=0.),
                                 'tail' if family.startswith('TAIL') else 'equal')
            orders.append(book.orders(r,plan).assign(arm=arm))
            allocations.append(plan)
    return dict(signals=q.rename_axis('date').reset_index(),allocation=pd.concat(allocations,ignore_index=True),
                intents=pd.concat(orders,ignore_index=True))


def preflight():
    inputs()
    _,active = baskets('validation')
    x = legacy.signals('validation',active)
    w = plans(x)
    altered = x.copy()
    altered.loc[x.index[70]:,'long'] = ~altered.loc[x.index[70]:,'long']
    cols = ['LAG1','LAG5','RATE']
    pd.testing.assert_frame_equal(w[cols].iloc[:71],plans(altered)[cols].iloc[:71],check_exact=True)
    sim,size = null.fixed_runs([1,0,0,1,1,0,1],200,np.random.default_rng(14))
    assert len(np.unique(sim,axis=0))==size and size>1
    save(OUT/'ready.json',dict(paths=fixed.review.check(),seeds=list(legacy.MEMBERS),example=size,
         validation_error=float((x.reference-x.average).abs().max())))


def plan(phase):
    fixed.seal(phase,FAMILIES,design(phase,FAMILIES))


def settle(phase):
    families,frames = fixed.check_lock(phase,design)
    comparisons = []
    for family in families:
        for k in ARMS[1:]+(MEMBERS if family=='BASE' else ()):
            other = label(family,k)
            comparisons.extend([(family,other),(other,'BASE')])
        if family!='BASE':
            comparisons.append((family,'BASE'))
    data = fixed.replay(phase,frames,REFS,comparisons)
    q = frames['signals']
    data['audit'] = dict(active=len(q),split=int(q.split.sum()),mean_vote_conflict=int((q.vote!=q.long).sum()),
                         short=int((~q.long).sum()),max_error=float((q.average-q.reference).abs().max()))
    save(OUT/f'{phase}.json',data)


def distributions(x,y,dates):
    gap = (x-y.mean(0))*1.e4
    values = (y.mean(1)*1.e4)
    center = float(x.mean()*1.e4)
    cuts = {}
    for year in np.unique(dates.year):
        keep = dates.year!=year
        cuts[str(year)] = float(np.mean(x[keep])*1.e4-np.median(y[:,keep].mean(1))*1.e4)
    return dict(bps=center,median=float(np.median(values)),q95=float(np.quantile(values,.95)),
                upper=float((1+(values>=center-1.e-10).sum())/(1+len(values))),
                trim10=float(np.sort(gap)[:-10].mean()),deleted=cuts)


def scalar_check(t,raw,signs,fee,rate,reference):
    chosen = raw.copy()
    chosen[:,0,:] *= signs[:,None]
    chosen[:,1,:] *= (~signs)[:,None]
    ref = t.replay(chosen,fee,rate).net.to_numpy()
    np.testing.assert_allclose(ref,reference,rtol=0,atol=1.e-12)
    return float(np.max(np.abs(ref-reference)))


def randomized(phase):
    lock = read(OUT/f'{phase}_lock.json')
    assert all(sha(OUT/k)==v for k,v in lock['files'].items())
    data = read(OUT/f'{phase}.json')
    w = pd.read_parquet(OUT/f'{phase}_weekly.parquet')
    active = book.roster(phase)[1]
    t = book.Tape(pd.read_parquet(book.frame_path(phase)),active.index)
    signal = book.legacy(active.index,phase).gt(0).to_numpy()
    valid = active.to_numpy()
    sim,info = null.paths(signal,t.dates.year.to_numpy(),valid,RANDOM)
    all_z = np.vstack([signal,sim])
    targets = pd.read_parquet(OUT/f'{phase}_intents.parquet')
    assessment,daily,dist = [],[],[]
    for family in FAMILIES:
        def one(mode):
            return t.dense(targets[targets.arm.eq(label(family,mode))])
        long,short = one('LONG'),one('SHORT')
        raw = long+short
        h = raw*t.fill
        returns = np.where(t.miss,0.,t.asset)
        assert not h[~valid].any()
        local = {}
        for fee,rate in book.COSTS:
            def observed(mode):
                sub = w[w.arm.eq(label(family,mode))&w.fee.eq(fee)]
                assert list(sub.date)==list(t.dates)
                return sub.net.to_numpy()
            panel = null.net_paths(h,returns,t.days,all_z,fee,rate)
            np.testing.assert_allclose(observed('OLD'),panel[0],atol=1.e-12,rtol=0)
            check = max(scalar_check(t,raw,all_z[i],fee,rate,panel[i]) for i in range(4))
            x,y = panel[0],panel[1:]
            result = distributions(x,y,t.dates)
            gap = (x-y.mean(0))*1.e4
            against = {k:float((x-observed(k)).mean()*1.e4) for k in ARMS[1:]}
            durations = (t.schedule.exit_at-t.schedule.entry_at).dt.total_seconds().to_numpy()/86400
            stats = fixed.review.pairs.statistics(panel,durations[None,:])
            simple = {k:dict(observed=float(stats[0,j]),median=float(np.median(stats[1:,j])),
                     q05=float(np.quantile(stats[1:,j],.05)),q95=float(np.quantile(stats[1:,j],.95)))
                     for j,k in enumerate(fixed.review.pairs.BASIC)}
            assessment.append(dict(family=family,fee=fee,statistics=simple,against=against,
                                  check=check,**result))
            daily.extend(dict(family=family,fee=fee,date=d,actual=x[i],expected=y[:,i].mean(),gap=gap[i])
                         for i,d in enumerate(t.dates))
            local[fee] = stats[1:,1]
            if family=='BASE':
                a,b = [(w[w.arm.eq(label(family,m))&w.fee.eq(fee)]) for m in ('LONG','SHORT')]
                econ = lambda g:(g.gross_ret-g.borrow_cost).to_numpy()
                assessment[-1]['shifts'] = null.shift_test(signal[valid],(econ(a)-econ(b))[valid])
            print('permuted',phase,family,fee,flush=True)
        for i in range(RANDOM):
            dist.append((family,i,local[10][i],local[30][i]))
    dist = pd.DataFrame(dist,columns=['family','sample','bp10','bp30'])
    save(OUT/f'{phase}_effects.parquet',pd.DataFrame(daily))
    save(OUT/f'{phase}_null.parquet',dist.pivot(index='sample',columns='family').pipe(
        lambda g:g.set_axis(['_'.join(k) for k in g.columns],axis=1)).reset_index())
    save(OUT/f'{phase}_random.json',dict(years=info,space=str(math.prod(int(r['possible']) for r in info)),
         sample=RANDOM,distinct=len(np.unique(sim,axis=0)),accounts=assessment,
         audit=data['audit'],ledger=sha(OUT/f'{phase}_weekly.parquet')))


def report():
    data = fixed.gather(fixed.PHASES)
    passed = True
    for p in fixed.PHASES:
        x = read(OUT/f'{p}_random.json')
        assert sha(OUT/f'{p}_weekly.parquet')==x['ledger']
        for r in x['accounts']:
            if r['family']=='BASE':
                passed &= r['bps']>r['q95'] and all(r['against'][k]>0. for k in ('LONG','HALF','LAG1'))
                if p=='test':
                    passed &= min(r['deleted'].values())>0.
            else:
                passed &= r['bps']>r['median']
        assert len(x['accounts'])==2*len(FAMILIES)
        data[p+'_random'] = x
    data['historical_timing'] = bool(passed)
    data['files'] = fixed.stamp()
    save(OUT/'summary.json',data)
    print('historical timing screen',passed,flush=True)


if __name__=='__main__':
    stage = sys.argv[1]
    if stage=='publish':
        steps = dict(preflight=['ready.json'])
        for phase in fixed.PHASES:
            steps[phase+'_plan'] = [f'{phase}_lock.json',f'{phase}_signals.parquet',f'{phase}_allocation.parquet',
                                    f'{phase}_intents.parquet']
            steps[phase] = [f'{phase}.json',f'{phase}_weekly.parquet',f'{phase}_intervals.parquet',f'{phase}_years.parquet']
            steps[phase+'_random'] = [f'{phase}_random.json',f'{phase}_null.parquet',f'{phase}_effects.parquet']
        steps['report'] = ['summary.json']
        needs = fixed.NEEDS+['sleeve_factorial_a001_report','gaussian_direction_a001_history']
        publish(Path(__file__),sys.argv[2],inputs,steps,needs,protocol=PROTOCOL,
                deps=fixed.deps()+[Path(legacy.__file__),Path(null.__file__)])
    else:
        if stage=='preflight':
            preflight()
        elif stage=='report':
            report()
        elif stage.endswith('_plan'):
            plan(stage.split('_')[0])
        elif stage.endswith('_random'):
            randomized(stage.split('_')[0])
        else:
            assert stage in fixed.PHASES
            settle(stage)

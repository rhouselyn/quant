"""Small, auditable alternatives to the long-sleeve neural weight policy."""
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

import hybrid_portfolio as book
import hybrid_trial as trial
from hybrid_persistent import O, OUT, ROOT, read, publish, save, sha

PROTOCOL = ROOT/'docs/research_20261213_additive_weights_protocol.md'
OLD = O/'b0_weight_extension_v1/a002'
CACHE = O/'pure_daily_backbone_v1/a001'
MODEL = O/'pure_long_net_training_v1/a001'
LABEL = O/'dataset_v2/snapshots/BQ_F0_r2/labels.parquet'
PROXY = book.PRIOR/'proxy_orders.parquet'
ARMS = ('REAL','TRACE','RESET','REAL_FREE')
FIELDS = ('daily','gap','intraday','range','volume','liquidity')
BLOCKS = (('d04',-4,None),('d16',-16,-4),('d32',-32,-16))
TERMS = [f'{b}_{stat}_{field}' for b,_,_ in BLOCKS for stat in ['mean','abs'] for field in FIELDS]
CUTOFF = pd.Timestamp('2018-01-01',tz='Asia/Shanghai')


def inputs():
    base = trial.inputs()
    base += book.locked(book.PRIOR/'summary.json',PROXY)
    base += book.locked(CACHE/'manifest.json',LABEL)
    base += book.locked(OLD/'manifest.json',*sorted((OLD/'source').glob('*.py')),
                        CACHE/'data.json',CACHE/'panel.npz',MODEL/'fit.json',MODEL/'TAIL_42.pt',MODEL/'TAIL_43.pt')
    assert read(CACHE/'data.json')['sha']==sha(CACHE/'panel.npz')
    assert pd.Timestamp(read(CACHE/'data.json')['latest_label_clock'])<CUTOFF
    return base


@lru_cache
def teacher():
    sys.path.insert(0,str(OLD/'source'))
    import run_b0_weight_extension as b
    assert Path(b.__file__).parent==OLD/'source' and b.model.MODEL==MODEL
    return b


@lru_cache
def price():
    with np.load(CACHE/'panel.npz') as data:
        return {k:data[k] for k in ('dates','names','x')}


def features(x):
    """Return per-stock summaries of three nonintersecting blocks, before demeaning."""
    assert x.shape[-2:]==(32,7)
    observed = x[...,6].astype(bool)
    valid = (observed.sum(-1)>=24)&observed[...,-1]
    cols = []
    for _,begin,end in BLOCKS:
        ok = observed[...,begin:end,None]
        v = np.where(ok,x[...,begin:end,:6],0.).astype('float64')
        n = np.maximum(1,ok.sum(-2))
        cols.extend([v.sum(-2)/n,np.abs(v).sum(-2)/n])
    return np.concatenate(cols,-1),valid


def windows(pack,days,symbols):
    dates = pd.DatetimeIndex(pack['dates'])
    assert dates.is_monotonic_increasing and dates.is_unique
    last = dates.searchsorted(days,side='right')-1
    assert min(last)>=31 and (dates[last]<=days).all()
    names = pd.Index(pack['names'])
    idx = names.get_indexer(np.asarray(symbols).ravel()).reshape(len(days),20)
    assert idx.min()>=0
    return pack['x'][last[:,None,None]+np.arange(-31,1),idx[:,:,None]]


def proxy():
    g = pd.read_parquet(PROXY)
    g = g[g.is_long].sort_values(book.KEY)
    assert len(g)==8200 and not g.duplicated(book.KEY).any()
    assert (g.groupby('date').size()==20).all() and g.date.max()<CUTOFF.tz_localize(None)
    assert (pd.to_datetime(g.fold_cutoff,utc=True)<=g.date.dt.tz_localize('Asia/Shanghai')).all()
    days = pd.DatetimeIndex(g.date.unique())
    x = windows(price(),days,g.symbol.to_numpy())
    f = pd.read_parquet(LABEL,columns=book.KEY+['entry_at','exit_at','valid','ret','label_available_at'],
                        filters=[('date','<',CUTOFF.tz_localize(None))])
    use = f.valid & (f.entry_at<f.exit_at)&(f.exit_at<=f.label_available_at)&(f.label_available_at<CUTOFF)
    targets = g.merge(f.loc[use,book.KEY+['ret','label_available_at']],how='left',on=book.KEY,validate='one_to_one')
    assert list(targets.symbol)==list(g.symbol) and list(targets.date)==list(g.date)
    y = np.clip(np.expm1(targets.ret.to_numpy(float)).reshape(len(days),20),-.4,.4)
    return x,y,targets.label_available_at.max()


def raw_teacher(x,valid):
    b = teacher()
    z = torch.from_numpy(x[valid])
    nets = []
    for seed in (42,43):
        n = b.model.stocknet.Retainer().eval()
        path = MODEL/f'TAIL_{seed}.pt'
        assert sha(path)==read(MODEL/'fit.json')[path.stem]['weights']
        n.load_state_dict(torch.load(path,weights_only=True,map_location='cpu')['net'])
        nets.append(n)
    out = np.full(valid.shape,np.nan)
    with torch.no_grad():
        out[valid] = torch.stack([n(z)[:,0] for n in nets]).mean(0).double().numpy()
    return out


def demean(a,ok):
    count = np.maximum(ok.sum(1,keepdims=True),1)[...,None]
    a = np.where(ok[...,None],a,0.)
    return np.where(ok[...,None],a-a.sum(1,keepdims=True)/count,0.)


def solve(x,observed,y,mode):
    valid = observed&np.isfinite(y)
    valid &= (valid.sum(1)>=16)[:,None]
    n = valid.sum(1)
    w = valid/np.maximum(n,1)[:,None]/np.sum(n>0)
    v = demean(x,valid)
    target = demean(y[...,None],valid)[...,0]
    scale = np.maximum(np.sqrt((w[...,None]*v*v).sum((0,1))),.05)*6.
    X = (v/scale).reshape(-1,len(TERMS))
    wt = X.T*w.ravel()
    betas = np.linalg.solve(wt@X+.01*np.eye(len(TERMS)),wt@target.ravel())
    fit = (X@betas).reshape(valid.shape)
    rms = np.sqrt((w*fit**2).sum())
    unit = rms if mode=='REAL' else .65
    assert rms>1e-9
    coef = betas/scale
    np.testing.assert_allclose(v@coef,fit,rtol=0,atol=1e-12)
    return dict(days=int(np.sum(n>0)),samples=int(n.sum()),unit=float(unit),rms=float(rms),
                r2=1-float((w*(target-fit)**2).sum()/(w*target**2).sum()),
                coefficients={k:float(v) for k,v in zip(TERMS,coef)})


def fit():
    x,y,end = proxy()
    f,known = features(x)
    assert end<CUTOFF
    data = dict(latest=end.isoformat(),REAL=solve(f,known,y-2*np.minimum(y,0)**2,'REAL'),
                TRACE=solve(f,known,raw_teacher(x,known),'TRACE'))
    save(OUT/'fit.json',data)
    print('supervised days',data['REAL']['days'],data['TRACE']['days'])


def preflight():
    inputs()
    x,y,end = proxy()
    assert x.shape==(410,20,32,7) and y.shape==(410,20) and end<CUTOFF
    f,v = features(x)
    reverse,rv = features(x[:,::-1])
    np.testing.assert_array_equal(f,reverse[:,::-1])
    np.testing.assert_array_equal(v,rv[:,::-1])
    assert np.isfinite(f).all() and len(TERMS)==36
    z = raw_teacher(x[:2],v[:2])
    assert np.isfinite(z[v[:2]]).all()
    b = pd.Series(.05,index=range(20))
    np.testing.assert_allclose(teacher().model.cost.project(b,b,pd.Series(dtype=float),.4),b,atol=1e-12,rtol=0)
    date_sanity = pd.DatetimeIndex([pd.Timestamp('2017-07-07')])
    pack = price()
    days = pd.DatetimeIndex(pack['dates'])
    ids = pack['names'][:20]
    short = dict(names=pack['names'],dates=days[days<=date_sanity[0]],x=pack['x'][days<=date_sanity[0]])
    np.testing.assert_array_equal(windows(pack,date_sanity,ids),windows(short,date_sanity,ids))
    save(OUT/'ready.json',dict(observed=int(v.sum()),labels=int(np.isfinite(y).sum()),latest=end.isoformat()))


def explain(f,known,rule):
    row = np.array([rule['coefficients'][k] for k in TERMS])
    terms = demean(f,known)*row
    score = terms.sum(-1)
    q = 1+.5*np.tanh(score/rule['unit'])
    relative = np.where(known,q,0.)
    mass = relative.sum(1,keepdims=True)
    weights = .05*np.where(known,relative*known.sum(1,keepdims=True)/np.where(mass>0,mass,1.),1.)
    np.testing.assert_allclose(weights.sum(1),1.,atol=1e-12,rtol=0)
    return score,terms,weights


def plan(phase,arms):
    b = teacher()
    r,active = book.roster(phase)
    days = active.index
    sign = book.legacy(days,phase)
    assert sign.notna().equals(active)
    base = b.transfer.targets(r[r.side==1],.05)
    tickers = np.stack([base[d].index.to_numpy() for d in days])
    x = windows(price(),days,tickers)
    f,known = features(x)
    rules = read(OUT/'fit.json')
    weights,explanations = {},[]
    for k in ['REAL','TRACE']:
        if k not in arms:
            continue
        score,terms,proposals = explain(f,known,rules[k])
        weights[k] = {d:pd.Series(v,index=base[d].index) for d,v in zip(days,proposals)}
        g = pd.DataFrame(terms.reshape(-1,len(TERMS)),columns=TERMS)
        g['rule'],g['date'],g['symbol'] = k,days.repeat(20),tickers.ravel()
        explanations.append(g.assign(score=score.ravel(),proposal=proposals.ravel(),eligible=known.ravel()))
    # This reference is generated from the two original networks, without validation outcomes.
    weights['TAIL'] = b.model.proposal('test',days,base,price())
    weights['RESET'] = weights['TAIL']
    if 'REAL_FREE' in arms:
        weights['REAL_FREE'] = weights['REAL']
    keys = ['BASE','TAIL',*arms]
    previous = {k:pd.Series(dtype=float) for k in keys}
    prev_long,rows = False,[]
    z = active&sign.gt(0)
    for d in days:
        p = pd.DataFrame(dict(date=d,symbol=base[d].index,BASE=.05,go_long=z.at[d],
                              reentry=z.at[d] and not prev_long))
        for k in keys[1:]:
            last = pd.Series(dtype=float) if k=='RESET' and not prev_long else previous[k]
            s = b.model.cost.project(base[d],weights[k][d],last,0. if k=='REAL_FREE' else .4)
            assert (s.to_numpy()>=.025-1e-12).all() and (s.to_numpy()<=.075+1e-12).all()
            p[k] = s.to_numpy()
            previous[k] = s
        rows.append(p)
        prev_long = z.at[d]
    result = pd.concat(rows,ignore_index=True)
    ref = r.loc[r.side==1].sort_values(book.KEY)
    assert list(result.date)==list(ref.date) and list(result.symbol)==list(ref.symbol)
    np.testing.assert_allclose(result.TAIL,ref['tail'],rtol=0,atol=1e-12)
    alloc = pd.concat([book.decision(k,active,z,'tail') for k in keys],ignore_index=True)
    return dict(allocation=alloc,weights=result,**({'terms':pd.concat(explanations,ignore_index=True)} if explanations else {}))


def commit(phase,arms):
    data = plan(phase,arms)
    lock = dict(arms=list(arms),files={'fit.json':sha(OUT/'fit.json')})
    for name,frame in data.items():
        path = OUT/f'{phase}_{name}.parquet'
        save(path,frame)
        lock['files'][path.name] = sha(path)
    save(OUT/f'{phase}_lock.json',lock)
    print('locked',phase,arms)


def settle(phase):
    lock = read(OUT/f'{phase}_lock.json')
    assert all(sha(OUT/k)==v for k,v in lock['files'].items())
    data = plan(phase,lock['arms'])
    for key,g in data.items():
        pd.testing.assert_frame_equal(g,pd.read_parquet(OUT/f'{phase}_{key}.parquet'),check_exact=True)
    weights = data['weights']
    r,active = book.roster(phase)
    ref = pd.read_parquet(trial.PARENT/f'{phase}_weekly.parquet')
    subset = active.index[:(23 if phase=='validation' else 8)]
    tape = book.Tape(pd.read_parquet(book.frame_path(phase)),subset)
    ledgers,errors,changed = [],{},{}
    for k,a in data['allocation'].groupby('arm',sort=False):
        p = r.drop(columns='tail').merge(weights[book.KEY+[k]],on=book.KEY,how='left',validate='many_to_one')
        p['tail'] = np.where(p.side==1,p[k],p.equal)
        assert p['tail'].notna().all()
        g,err = book.settlement(a,phase,(p,active))
        errors.update(err)
        d = book.orders(p[p.date.isin(subset)],a[a.date.isin(subset)])
        for f,rate in book.COSTS:
            errors['bridge'+k+str(f)] = book.assert_same(tape.replay(tape.dense(d),f,rate),tape.bridge(d,f,rate))
            if k in ('BASE','TAIL'):
                old = ref[ref.arm.eq(k)&ref.fee.eq(f)]
                errors['reference'+k+str(f)] = book.assert_same(g[g.fee.eq(f)],old)
        ledgers.append(g)
        diff = (weights[k]-weights.TAIL).abs().where(weights.go_long,0).groupby(weights.date).sum()
        changed[k] = dict(weeks=int((diff>1e-10).sum()),mean_l1=float(diff.mean()))
    w = pd.concat(ledgers,ignore_index=True)
    save(OUT/f'{phase}_weekly.parquet',w)
    save(OUT/f'{phase}_checks.json',dict(errors=errors,changed=changed,
        reentry=int(weights.loc[weights.reentry,'date'].nunique()),long=int(weights.loc[weights.go_long,'date'].nunique())))
    if phase=='validation':
        t = {(r['arm'],r['fee'],r['period']):r for r in book.compare(w)}
        selected = [k for k in ARMS[:3] if trial.valid(t,k) and
                    (k!='RESET' or min(t[k,f,'all']['vs_tail'] for f,_ in book.COSTS)>0)]
        save(OUT/'choice.json',dict(selected=selected,validation_lock=sha(OUT/'validation_lock.json'),
             validation_ledger=sha(OUT/'validation_weekly.parquet')))
        print('qualified',selected)


def conditional(replay=False):
    chosen = trial.eligible()
    if not chosen:
        save(OUT/('test_checks.json' if replay else 'test_lock.json'),dict(skipped=True))
        return
    if replay:
        assert read(OUT/'test_lock.json')['arms']==chosen
        settle('test')
    else:
        commit('test',chosen)


def report():
    chosen = trial.eligible()
    data = dict(selected=chosen,verdict={k:{} for k in chosen})
    for phase in trial.PHASES:
        if phase=='test' and not chosen:
            assert read(OUT/'test_checks.json')['skipped'] and not (OUT/'test_weekly.parquet').exists()
            continue
        rows = book.compare(pd.read_parquet(OUT/f'{phase}_weekly.parquet'))
        data[phase+'_metrics'] = rows
        t = {(r['arm'],r['fee'],r['period']):r for r in rows}
        for k in chosen:
            good = all(trial.fullwin(t,k,f,p) for p in ['all','early'] for f,_ in book.COSTS)
            v = data['verdict'][k]
            v[phase+'_vs_tail'] = all(trial.fullwin(t,k,f,'all','TAIL') for f,_ in book.COSTS)
            v['robust'] = v.get('robust',True) and all(t[k,f,'all']['ci'][0]>0 and
                          t[k,f,'all']['trim']['10']>0 for f,_ in book.COSTS)
            if phase=='test':
                v['passed'] = good
                v['robust'] &= good
    data['files'] = {p.name:sha(p) for p in OUT.iterdir() if p.suffix in ('.parquet','.json')
                     and p.name not in ('summary.json','jobs.json','manifest.json')}
    save(OUT/'summary.json',data)
    print('verdict',data['verdict'])


if __name__=='__main__':
    action = sys.argv[1]
    if action=='publish':
        publish(Path(__file__),sys.argv[2],inputs,dict(preflight=['ready.json'],fit=['fit.json'],
            plan=['validation_lock.json','validation_allocation.parquet','validation_weights.parquet',
                  'validation_terms.parquet'],validation=['validation_weekly.parquet','validation_checks.json','choice.json'],
            conditional=['test_lock.json'],history=['test_checks.json'],report=['summary.json']),
            book.PRODUCERS+['sleeve_factorial_a001_report','pure_daily_backbone_a001_build',
            'pure_long_net_training_a001_history','b0_weight_extension_a002_replay'],
            deps=[Path(trial.__file__),Path(book.__file__),book.PARENT],protocol=PROTOCOL)
    else:
        torch.set_num_threads(1)
        {'preflight':preflight,'fit':fit,'plan':lambda:commit('validation',ARMS),'validation':lambda:settle('validation'),
         'conditional':conditional,'history':lambda:conditional(True),'report':report}[action]()


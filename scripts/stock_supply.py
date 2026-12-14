"""Stress a sealed portfolio's ability to locate stock, including a direction-preserving reserve."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

import run_borrow_stress as reference
from hybrid_persistent import OUT,ROOT,read,save,sha,publish

a,book = reference.accounts,reference.book
marks,fixed,limits = reference.marks,reference.fixed,reference.test
CONTROLS = ('BASE','XBUDGET')


def capacity(long,short,percent):
    """A pre-trade stock budget. No knowledge of subsequent order fills."""
    if percent not in limits.FRACTIONS:
        raise ValueError('unsupported locate rate')
    l,s = np.asarray(long,float),np.asarray(short,float)
    if (l.shape!=s.shape or not np.isfinite(l+s).all() or np.any(l<0.) or np.any(s<0.)
            or np.any(l+s>1.+1.e-10)):
        raise ValueError('invalid gross weights')
    p = percent/100.
    keep = np.where(l>=s,l-(1.-p)*s,p*l)
    reduced = s*p
    if (np.any(keep<0.) or np.any(keep>l+1.e-12) or np.any((keep-reduced)*(l-s)<-1.e-12)):
        raise ValueError('direction changed')
    return keep,reduced


def adjust(frame,pct):
    result = limits.constrained(frame,pct)
    weights = frame.groupby(['date','side']).target.sum().unstack().fillna(0.)
    weights = weights.reindex(columns=[1,-1],fill_value=0.)
    long,short = weights[1],weights[-1]
    remaining,second = capacity(long,short,pct)
    ratio = np.divide(remaining,long.to_numpy(),out=np.zeros(len(long)),where=long.to_numpy()>0.)
    selected = result.side.eq(1)
    result.loc[selected,'target'] *= result.loc[selected,'date'].map(pd.Series(ratio,index=weights.index)).to_numpy()
    check = result.groupby(['date','side']).target.sum().unstack().fillna(0.).reindex(columns=[1,-1],fill_value=0.)
    np.testing.assert_allclose(check.to_numpy(),np.column_stack((remaining,second)),rtol=0.,atol=1.e-12)
    if pct==100:
        np.testing.assert_array_equal(result.target,frame.target)
    return result


def spec(group):
    tag = group+'_extension'
    study,expected = {
        'plain':('plain_guard',('DEPTH','UNION','SPLIT')),
        'dual':('sync_guard',('XBOTH','XSYNC')),
        'jack':('fragile_root',('JACK',)),
        'range':('range_vote',('RANGE','R1','R4','R5','RM')),
    }[group]
    x = read(a.folder(tag)/'summary.json')['spec']
    added = tuple(x['supplement'])
    if not added or x['study']!=study or x['group']!=group:
        raise ValueError('expected verified supplemental accounts')
    if added!=expected:
        raise ValueError('supplement roster differs from registered study')
    return dict(group=group,study=study,source=tag,added=list(added),arms=[*CONTROLS,*added],
                cash=['CASH_'+name for name in added])


def material(group):
    cfg = spec(group)
    study,extension = cfg['study'],cfg['source']
    files = a.signed(study,['validation_weekly.parquet','validation_intents.parquet'])
    files += a.signed(extension,['positions.parquet','continuous_weekly.parquet'])
    files += a.signed('candidate_extension',['execution.parquet'])
    files += a.signed('borrow_stress',['cases.parquet'])
    files += a.signed('q1_december',data=True)
    files += book.locked(book.BENCH/'manifest.json',book.frame_path('validation'))
    files += book.locked(a.run('december_book')/'manifest.json',marks.CAL)
    files += book.locked(a.run('borrow_stress')/'manifest.json',marks.RAW,marks.HFQ)
    if group=='dual':
        files += a.signed('matched_portfolio',['validation_weekly.parquet','validation_intents.parquet'])
    names = [study,extension,'candidate_extension','borrow_stress']+(['matched_portfolio'] if group=='dual' else [])
    needs = [tag+'_'+a.run(tag).name+'_report' for tag in names]+['q1_december_a001_verify']
    for m in (reference,limits,book,marks):
        src = a.run('borrow_stress')/'source'/Path(m.__file__).name
        assert sha(src)==sha(Path(m.__file__))==read(a.run('borrow_stress')/'manifest.json')['files'][str(src)]
        files.append(src)
    return cfg,list(dict.fromkeys(files+[ROOT/f'docs/research_20261214_{k}_results.md' for k in names])),needs


def load_book(phase,cfg):
    arms = cfg['arms']
    def selected(path,keys):
        return pd.read_parquet(path,filters=[('arm','in',list(keys))])
    if phase=='validation':
        dest = a.run(cfg['study'])
        def get(suffix):
            if cfg['group']!='dual':
                return selected(dest/f'validation_{suffix}.parquet',arms)
            return pd.concat([selected(dest/f'validation_{suffix}.parquet',[k for k in arms if k!='XBUDGET']),
                   selected(a.run('matched_portfolio')/f'validation_{suffix}.parquet',['XBUDGET'])],ignore_index=True)
        g,w = get('intents'),get('weekly')
        raw = pd.read_parquet(book.frame_path(phase))
        n = 153
    else:
        assert phase=='continuous'
        dest = a.run(cfg['source'])
        g = selected(dest/'positions.parquet',arms)
        w = selected(dest/'continuous_weekly.parquet',arms)
        raw = pd.read_parquet(a.run('candidate_extension')/'execution.parquet')
        assert g.date.max()==w.date.max()==raw.date.max()==a.END[302]
        n = 302
    dates = pd.DatetimeIndex(sorted(w.date.unique()))
    assert len(dates)==n and set(w.arm)==set(arms)==set(g.arm)
    assert not g.duplicated(['date','arm','symbol','side']).any()
    g = g.loc[g.target.gt(0.),['date','arm','side','symbol','target']]
    total = g.groupby(['date','arm']).target.sum().unstack().reindex(dates).fillna(0.)
    np.testing.assert_allclose(total.iloc[13 if phase=='validation' else 0:].to_numpy(),1.,rtol=0.,atol=1.e-12)
    if phase=='validation':
        assert (total.iloc[:13].to_numpy()==0.).all()
    return book.Tape(raw,dates),g,w


def preflight(group):
    cfg,files,needs = material(group)
    lengths = {p:len(load_book(p,cfg)[1]) for p in ('validation','continuous')}
    assert len(needs)>4
    for pct in limits.FRACTIONS:
        l,s = capacity([1.,.75,.1,0.],[0.,.25,.9,1.],pct)
        np.testing.assert_allclose(l-s,[1.,.5,-.8*pct/100.,-pct/100.],rtol=0.,atol=1.e-12)
    save(OUT/'ready.json',dict(spec=cfg,inputs=len(files),counts=lengths))


def replay(group,phase):
    cfg = spec(group)
    assert cfg==read(OUT/'ready.json')['spec']
    t,g,original = load_book(phase,cfg)
    if phase=='continuous':
        data = a.run('q1_december')
        marks.RAW,marks.HFQ = data/'raw.parquet',data/'hfq.parquet'
    quotes = marks.market(t)
    out = OUT/'ledger'
    out.mkdir(exist_ok=True)
    rows,checks,files = [],[],{}
    for name in cfg['arms']+cfg['cash']:
        reserve = name.startswith('CASH_')
        arm = name.removeprefix('CASH_')
        x = g[g.arm.eq(arm)]
        baseline = t.dense(x)
        majority = np.sign((baseline[:,0]-baseline[:,1]).sum(1))
        for pct in limits.FRACTIONS:
            goal = adjust(x,pct) if reserve else limits.constrained(x,pct)
            target = t.dense(goal)
            target_net = (target[:,0]-target[:,1]).sum(1)
            opposite = majority*target_net < -1.e-12
            if reserve:
                assert not opposite.any()
                assert np.all(target[:,0]<=baseline[:,0]+1.e-12)
            np.testing.assert_allclose(target[:,1],baseline[:,1]*pct/100.,rtol=0.,atol=1.e-12)
            held = target*t.fill
            tracks = marks.paths(t,quotes,held)
            ledger = []
            for fee,rate in book.COSTS:
                w = t.replay(target,fee,rate)
                adverse = t.replay(target,fee,rate,penalty=.2)
                ref = original[original.arm.eq(arm)&original.fee.eq(fee)]
                assert list(w.date)==list(ref.date)
                np.testing.assert_allclose(w.short_w,ref.short_w*pct/100.,rtol=0.,atol=1.e-12)
                if not reserve:
                    np.testing.assert_allclose(w.long_w,ref.long_w,rtol=0.,atol=1.e-12)
                if pct==100:
                    checks.append(book.assert_same(w,ref))
                    np.testing.assert_allclose(adverse.net,ref.net_missing20,rtol=0.,atol=1.e-12)
                if pct in (0,50):
                    checks.append(book.assert_same(w,reference.sparse(goal,t.raw,fee,rate)))
                if pct==0:
                    assert not w.short_w.any() and not w.borrow_cost.any()
                w = w.assign(net_missing20=adverse.net,arm=name,fee=fee,percent=pct)
                v = marks.account(t,tracks,w)
                ledger.append(w)
                for n in ([153] if phase=='validation' else [295,302]):
                    sub = w.iloc[:n]
                    path = v[v.date<=sub.date.iloc[-1]]
                    risk = marks.limits(path)
                    metrics = book.metrics(sub)
                    assert metrics['weeks']==n and risk['dd']+1.e-12>=metrics['dd']
                    actual = majority[:n]*(sub.long_w-sub.short_w).to_numpy()<-1.e-12
                    rows.append(dict(arm=name,n=n,fee=fee,percent=pct,**metrics,mark=risk['dd'],peak=risk['peak'],
                       trough=risk['trough'],recovery=risk['recovery'],target_flips=int(opposite[:n].sum()),
                       filled_flips=int(actual.sum()),target_cash=float(1.-target[:n].sum((1,2)).mean()),
                       cash=float(1.-(sub.long_w+sub.short_w).mean()),gross_bp=float(sub.gross_ret.mean()*1e4),
                       borrow_bp=float(sub.borrow_cost.mean()*1e4),trade_bp=float(sub.trading_cost.mean()*1e4)))
            p = out/f'{phase}_{name}_{pct}.parquet'
            save(p,pd.concat(ledger,ignore_index=True))
            files[str(p.relative_to(OUT))] = sha(p)
            print(phase,name,pct,'checked',flush=True)
    save(OUT/f'{phase}.json',dict(rows=rows,checks=checks,files=files))


def report(group):
    cfg = spec(group)
    count = len(cfg['arms'])+len(cfg['cash'])
    old = pd.read_parquet(a.run('borrow_stress')/'cases.parquet').set_index(['arm','n','fee','percent'])
    table,errors,files = [],{},{}
    indicators = ['cagr','bp','sharpe','dd','mark','turn','borrow_bp','trade_bp','gross_bp']
    for phase in ('validation','continuous'):
        q = read(OUT/f'{phase}.json')
        assert len(q['checks'])==count*6 and len(q['files'])==count*5
        errors[phase] = max(q['checks'])
        fees = {}
        files.update(q['files'])
        for name,stamp in q['files'].items():
            p = OUT/name
            assert sha(p)==stamp
            w = pd.read_parquet(p)
            np.testing.assert_allclose(w.net,w.gross_ret-w.trading_cost-w.borrow_cost,atol=1.e-12,rtol=0.)
            for key,f in w.groupby(['arm','fee','percent']):
                assert f.date.is_monotonic_increasing and f.date.is_unique
                fees[key] = f.net.to_numpy()
        for n in ([153] if phase=='validation' else [295,302]):
            draws = book.blocks(n)
            for row in (r for r in q['rows'] if r['n']==n):
                arm,f,p = row['arm'],row['fee'],row['percent']
                net = fees[arm,f,p][:n]
                assert abs(net.mean()*1e4-row['bp'])<1.e-10
                if arm in CONTROLS:
                    np.testing.assert_allclose([row[k] for k in indicators],
                      old.loc[(arm,n,f,p),indicators].to_numpy(float),atol=1.e-9,rtol=0.)
                for label,base in [('base',('BASE',f,p)),('own',(arm,f,100)),
                                   ('passive',(arm.removeprefix('CASH_'),f,p))]:
                    for name,value in limits.difference(net,fees[base][:n],draws).items():
                        row[label+'_'+name] = value
                table.append(row)
    df = pd.DataFrame(table)
    assert len(table)==count*30 and not df.duplicated(['arm','n','fee','percent']).any()
    assert df[df.percent.eq(100)].passive_point.abs().max()<1.e-9
    lookup = {(r['arm'],r['n'],r['fee'],r['percent']):r for r in table}
    better = {}
    for name in cfg['cash']:
        states = {}
        for pct in (50,0):
            gaps = [limits.relative(lookup[name,n,f,pct],lookup[name[5:],n,f,pct])
                    for n in (153,295,302) for f,_ in book.COSTS]
            states[str(pct)] = all(min(g['annual_pp'],g['bp'])>1.e-10 and
                min(g['week_saved_pp'],g['mark_saved_pp'])>=-1.e-10 for g in gaps)
        better[name] = dict(scored=states,passed=all(states.values()))
    save(OUT/'cases.parquet',df)
    for key in ('cases.parquet','validation.json','continuous.json','ready.json'):
        files[key] = sha(OUT/key)
    save(OUT/'summary.json',dict(design=cfg,accounts=count,cases=len(df),checks=errors,files=files,
         judgments=limits.compare(table),reserve=better))
    print('verified',len(table),'availability scenarios',flush=True)


def main(path,group):
    key = sys.argv[1]
    if key=='publish':
        _,paths,needs = material(group)
        stages = dict(preflight=['ready.json'],validation=['validation.json'],continuous=['continuous.json'],
                      report=['cases.parquet','summary.json'])
        protocol = ROOT/f'docs/research_20261214_{group}_supply_protocol.md'
        deps = fixed.deps()+[Path(m.__file__) for m in (a,limits,reference)]+[Path(__file__)]
        publish(path,sys.argv[2],lambda:paths,stages,needs,deps=deps,protocol=protocol)
    elif key in ('validation','continuous'):
        replay(group,key)
    else:
        dict(preflight=preflight,report=report)[key](group)

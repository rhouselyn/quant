"""Freeze executable P6 targets and matched-volume controls before replaying FLOWSP."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

import root_flow as flow
import run_pair_kit as app
from hybrid_persistent import ROOT, OUT, sha, read, save, publish

audit,stock,book,marks = app.audit,app.stock,app.book,app.marks
policy,pair,old = app.policy,app.pair,app.old
K = flow.ARM
KEY = app.SIDE_KEY
PHASES = app.PHASES
Q1 = audit.run('q1_december')
KIT = audit.run('pair_kit')
NAME = audit.run('name_supply')
PROTOCOL = ROOT/'docs/research_20261214_flow_supply_protocol.md'
SAMPLES = ('cash','first','protected_short','last')
SCENES = (*app.SCENES,*('MATCH_'+k for k in policy.SCENARIOS))
NEEDS = (*app.NEEDS,'pair_kit','liquid_six','flow_extension')


def inputs():
    files = app.inputs()
    files += audit.signed('liquid_six',['validation_intents.parquet','validation_weekly.parquet',
                                         'validation_scenarios.parquet','test_scenarios.parquet'])
    files += audit.signed('flow_extension',['positions.parquet','continuous_weekly.parquet'])
    files += audit.signed('pair_kit',['cases.parquet']+
                         [f'{p}_{k}.parquet' for p in PHASES for k in ('panel','weeks')])
    for tag in ('pair_kit','flow_extension','liquid_six'):
        files.append(ROOT/f'docs/research_20261214_{tag}_results.md')
    for m in (app,pair,policy,old,stock):
        src = KIT/'source'/Path(m.__file__).name
        assert sha(src)==sha(Path(m.__file__))==read(KIT/'manifest.json')['files'][str(src)]
        files.append(src)
    files.append(ROOT/'tests/test_root_flow.py')
    return list(dict.fromkeys(files))


def original(phase):
    isval = phase=='validation'
    source = audit.run('liquid_six' if isval else 'flow_extension')
    def portion(key):
        return pd.read_parquet(source/(key+'.parquet'),filters=[('arm','=',K)])
    positions = portion('validation_intents' if isval else 'positions')
    return positions[positions.target>0.][KEY+['target']].reset_index(drop=True),portion(phase+'_weekly')


def amounts(extended):
    p = Q1/'raw.parquet' if extended else marks.RAW
    start = '2026-09-01' if extended else '2017-10-01'
    end = audit.END[302] if extended else audit.ORIGINAL
    frame = pd.read_parquet(p,columns=book.KEY+['amount'],
                 filters=[('date','>=',pd.Timestamp(start)),('date','<=',end)])
    assert frame.date.max()<=end
    out = frame.pivot(index='date',columns='symbol',values='amount').sort_index()
    assert out.columns.is_unique and len(out.columns)==580
    return out


def bars(prices,m,frame):
    dates = pd.DatetimeIndex(prices['sessions'][-20:])
    assert dates[-1]<=pd.Timestamp(m['date'])
    # Select by the same dated close calendar. A suspension does not remove a session.
    assert dates.isin(frame.index).all()
    p6 = m['p6']
    return dict(sessions=prices['sessions'][-20:],symbols=p6,
                amount=frame.loc[dates,p6].to_numpy(dtype=float))


def preflight():
    frozen = inputs()
    for phase,n in PHASES.items():
        f,w = original(phase)
        assert len(w)==2*n and len(f.date.unique())==n-(13 if phase=='validation' else 0)
        assert w.date.max()<=audit.END[302]
    save(OUT/'ready.json',dict(sources=len(frozen),scenarios=SCENES,phases=PHASES))


def store_example(name,case,p,b,avail):
    directory = OUT/'samples'
    directory.mkdir(exist_ok=True)
    save(directory/(name+'.json'),case)
    save(directory/(name+'_limit.json'),avail)
    if p is not None:
        np.savez_compressed(directory/(name+'.npz'),**p)
        np.savez_compressed(directory/(name+'_amount.npz'),**b)
    return {str(f.relative_to(OUT)):sha(f) for f in directory.glob(name+'*')}


def check(phase):
    lock = read(OUT/f'{phase}_lock.json')
    assert all(sha(OUT/p)==h for p,h in lock['files'].items())
    return lock


def observe(item,frames,models):
    m = item['market']
    d = pd.Timestamp(m['date'])
    p = app.panel(m['date']) if m['active'] else None
    q = dict(app.build(item,p,True),version='flow/1')
    b = bars(p,q['market'],frames[d>audit.ORIGINAL]) if p else None
    answer,sell = flow.explain(q,p,b,models)
    return q,p,b,answer,sell


def seal(phase):
    assert list(SCENES)==read(OUT/'ready.json')['scenarios']
    previous = set() if phase=='validation' else set(check('validation')['samples'])
    models = flow.core.weights(old.KIT/'weights')
    amounts_by_date = [amounts(False)]+([amounts(True)] if phase=='continuous' else [])
    rows,plan,examples,proofs = [],[],{},{}
    # New orders are inferred only from then-available inputs and then checked against old targets.
    for item in old.dated(phase):
        q,p,b,ans,sell = observe(item,amounts_by_date,models)
        day = ans['date']
        active = ans['active']
        record = dict(date=day,active=active)
        want = []
        if active:
            d = ans['decision']
            f = ans['facts']
            h = f['protection_before_supply']
            record.update(score=d['score'],main_long=d['main_long'],hedge=h,flips=d['flips'],
                          short=app.as_text(sell),risk=app.as_text(f),order=app.as_text(ans['ranking']))
            want.append('first')
            if not d['main_long'] and h>0.:
                want.append('protected_short')
            if day==old.ALLOWED:
                want.append('last')
        else:
            want.append('cash')
        for name in want:
            if name not in previous:
                avail = {s:float(w==.12) for s,w in sell.items()}
                proofs.update(store_example(name,q,p,b,avail))
                previous.add(name)
                examples[name] = day
        rows.append(record)
        plan.append((pd.Timestamp(day),ans['targets'],sell))
    panel = pd.DataFrame(rows)
    assert len(panel)==PHASES[phase] and panel.date.is_unique and panel.date.is_monotonic_increasing
    flags = pd.read_parquet(NAME/f'{phase}_screens.parquet',filters=[('p6','=',True)])
    known = {d:g.set_index('symbol').to_dict('index') for d,g in flags.groupby('date')}
    old_panel = pd.read_parquet(KIT/f'{phase}_panel.parquet')
    assert panel.date.equals(old_panel.date) and panel.active.equals(old_panel.active)
    active = panel.active.astype(bool)
    np.testing.assert_array_equal(panel.loc[active,'main_long'].to_numpy(),old_panel.loc[active,'main_long'].to_numpy())
    score_error = app.error(panel.score[active],old_panel.score[active],1.e-10)
    allocations = []
    for i,(day,orders,sell) in enumerate(plan):
        market = known.get(day,{})
        assert set(market)==set(sell)
        if sell:
            now = json.loads(panel.order.iloc[i])
            assert all((r['weight']==.12)==bool(market[r['symbol']]['LIQUID']) for r in now)
            assert all(abs(r['median']-market[r['symbol']]['amount'])<=1.e-6 for r in now)
        for k in SCENES:
            other = k.startswith('MATCH_')
            avail = app.scenario_map(sell,market,k.removeprefix('MATCH_'))
            if other:
                share = sum(v*avail[s] for s,v in sell.items())
                avail = dict.fromkeys(sell,share)
            y = pair.limit(orders,sell,avail)
            for r in y['targets']:
                allocations.append((day,K,k,r['side'],r['symbol'],r['weight']))
    data = pd.DataFrame(allocations,columns=['date','arm','scenario','side','symbol','target'])
    # Independent table accounting against signed, positive original positions.
    prior,_ = original(phase)
    errors = {}
    for k in SCENES:
        if k in app.RATES:
            target = stock.adjust(prior,app.RATES[k])
        else:
            named,uniform,_ = policy.shorten(prior,flags,k.removeprefix('MATCH_'))
            target = uniform if k.startswith('MATCH_') else named
        expected = app.as_indexed(target)
        actual = app.as_indexed(data[data.scenario.eq(k)])
        assert actual.index.equals(expected.index)
        errors[k] = app.error(actual,expected)
    for k,df in [('positions',data),('panel',panel)]:
        dest = OUT/f'{phase}_{k}.parquet'
        save(dest,df)
        proofs[dest.name] = sha(dest)
    save(OUT/f'{phase}_lock.json',dict(files=proofs,samples=examples,n=len(data),score=score_error,
                                      errors=errors,max_target=max(errors.values())))
    print('locked',phase,len(panel),len(data),max(errors.values()),flush=True)


def comparators(phase,k):
    others = app.controls(phase,k)
    def extra(parent,filters):
        cases = pd.read_parquet(parent/'cases.parquet',filters=filters)
        weeks = pd.read_parquet(parent/(f'{phase}_weeks.parquet' if parent==KIT else f'{phase}_{k}.parquet'),
                                filters=filters)
        return cases.set_index(['n','fee'],verify_integrity=True),weeks
    others['lite'] = extra(KIT,[('scenario','=',k)])
    if k in policy.SCENARIOS:
        others['xboth'] = extra(NAME,[('mode','=','names'),('arm','=','XBOTH'),('scenario','=',k)])
    return others


def rate(row,z,controls,draws):
    n,fee = row['n'],row['fee']
    for key,(details,w) in controls.items():
        u = w[w.fee.eq(fee)].iloc[:n]
        assert len(z)==len(u)==n and list(z.date)==list(u.date)
        v = details.loc[n,fee]
        for name,value in book.metrics(u).items():
            assert abs(value-v[name])<1.e-10
        gap = stock.limits.relative(row,v)
        prior = stock.limits.difference(z.net.to_numpy(),u.net.to_numpy(),draws)
        assert abs(prior['point']-gap['bp'])<1.e-10
        row.update({key+'_'+field:d for field,d in {**gap,**prior}.items()})
        if key=='base':
            row.update(stock.limits.classify(gap))
        if key=='split':
            row['simple'] = all(d>=-limit-1.e-10 for d,limit in zip(gap.values(),(2.,2.,.05,1.,1.),strict=True))
        if key=='lite':
            row['increment'] = (gap['annual_pp']>1.e-10 and gap['bp']>(.5 if n==295 and fee==10 else 0.)+1.e-10
                    and gap['sharpe']>=-.03-1.e-10 and min(gap['week_saved_pp'],gap['mark_saved_pp'])>=-1.-1.e-10)


def value(phase):
    check(phase)
    if phase=='continuous':
        marks.RAW,marks.HFQ = Q1/'raw.parquet',Q1/'hfq.parquet'
        src = audit.run('candidate_extension')/'execution.parquet'
    else:
        src = book.frame_path(phase)
    base,original_w = original(phase)
    f = pd.read_parquet(OUT/f'{phase}_positions.parquet')
    dates = pd.DatetimeIndex(pd.read_parquet(OUT/f'{phase}_panel.parquet').date)
    t = book.Tape(pd.read_parquet(src),dates)
    full = t.dense(base)
    signs = np.sign((full[:,0]-full[:,1]).sum(1))
    market = marks.market(t)
    draws = {n:book.blocks(n) for n in ([153] if phase=='validation' else [295,302])}
    prices = read(audit.run('liquid_six' if phase=='validation' else 'flow_extension')/'summary.json')['paths']
    expected = {(v['fee'],v['phase']):v for v in prices if v['arm']==K and not v['stress'] and v['period']=='all'}
    issues,results,ledger = [],[],[]
    for scene in app.SCENES:
        controls = comparators(phase,scene)
        group = [scene] if scene in app.RATES else ['MATCH_'+scene,scene]
        volume = {}
        for k in group:
            frame = f.loc[f.scenario.eq(k),KEY+['target']]
            target = t.dense(frame)
            assert (signs*(target[:,0]-target[:,1]).sum(1)>=-1.e-12).all()
            path = marks.paths(t,market,target*t.fill)
            for fee,annual in book.COSTS:
                w = t.replay(target,fee,annual)
                w['net_missing20'] = t.replay(target,fee,annual,penalty=.2).net
                issues.append(book.assert_same(w,stock.reference.sparse(frame,t.raw,fee,annual)))
                if k=='100':
                    ref = original_w[original_w.fee.eq(fee)]
                    issues.extend([book.assert_same(w,ref),app.error(w.net_missing20,ref.net_missing20)])
                w = w.assign(arm=K,fee=fee,scenario=k,buy=target[:,0].sum(1),sell=target[:,1].sum(1))
                ledger.append(w)
                series = marks.account(t,path,w)
                if k.startswith('MATCH_'):
                    volume[fee] = w
                if k in policy.SCENARIOS:
                    np.testing.assert_allclose(w[['buy','sell']],volume[fee][['buy','sell']],atol=1.e-12,rtol=0.)
                for n,indices in draws.items():
                    z = w.iloc[:n]
                    r = marks.limits(series[series.date<=z.date.iloc[-1]])
                    row = dict(phase=phase,n=n,fee=fee,scenario=k,arm=K,**book.metrics(z),mark=r['dd'],
                         peak=r['peak'],trough=r['trough'],recovery=r['recovery'],
                         fraction=float(target[:n,1].sum()/full[:n,1].sum()),
                         filled_flips=int((signs[:n]*(z.long_w-z.short_w).to_numpy()<-1.e-12).sum()),
                         target_cash=float(1.-target[:n].sum((1,2)).mean()),gross_bp=z.gross_ret.mean()*1.e4,
                         trade_bp=z.trading_cost.mean()*1.e4,borrow_bp=z.borrow_cost.mean()*1.e4)
                    assert row['mark']>=row['dd']-1.e-12
                    if k=='100' and n==len(w):
                        issues.append(app.error(row['mark'],expected[fee,phase]['dd']))
                    if k in ('LIQUID','THIN'):
                        assert abs(row['fraction']-(.6 if k=='LIQUID' else .4))<1.e-12
                    if k in policy.SCENARIOS:
                        gap = stock.limits.difference(z.net.to_numpy(),volume[fee].net.iloc[:n].to_numpy(),indices)
                        row.update({'volume_'+l:v for l,v in gap.items()})
                    if k==scene:
                        rate(row,z,controls,indices)
                    results.append(row)
        print('checked',phase,scene,flush=True)
    save(OUT/f'{phase}_weeks.parquet',pd.concat(ledger,ignore_index=True))
    save(OUT/f'{phase}_cases.parquet',pd.DataFrame(results))
    save(OUT/f'{phase}_values.json',dict(max_weekly=max(issues),ledgers=len(ledger),cases=len(results)))


def report():
    locks = [check(p) for p in PHASES]
    examples = {k:v for meta in locks for k,v in meta['samples'].items()}
    assert set(examples)==set(SAMPLES)
    frame = pd.concat([pd.read_parquet(OUT/f'{p}_cases.parquet') for p in PHASES],ignore_index=True)
    assert len(frame)==78 and not frame.duplicated(['fee','n','scenario']).any()
    auxiliary = frame[frame.scenario.str.startswith('MATCH_')]
    table = frame[~frame.scenario.str.startswith('MATCH_')].copy()
    assert len(table)==54 and len(auxiliary)==24
    criteria = ('full','risk','simple','increment')
    for key in criteria:
        assert not table[key].isna().any()
        table[key] = table[key].astype(bool)
    counts = {n:{k:int(g[k].sum()) for k in criteria} for n,g in table.groupby('scenario')}
    save(OUT/'cases.parquet',table)
    save(OUT/'matched.parquet',auxiliary.dropna(axis=1,how='all'))
    paths = {k:h for q in locks for k,h in q['files'].items()}
    paths.update({p.name:sha(p) for p in OUT.iterdir() if p.suffix in ('.json','.parquet')
                  and p.stem not in ('summary','jobs','manifest')})
    save(OUT/'summary.json',dict(cases=len(table),matched=len(auxiliary),observations=sum(PHASES.values()),
          scenarios=counts,verdicts={k:bool(table[k].all()) for k in criteria},examples=examples,
          decisions=sum(p['n'] for p in locks),max_target=max(p['max_target'] for p in locks),
          max_score=max(p['score'] for p in locks),
          max_book=max(read(OUT/f'{p}_values.json')['max_weekly'] for p in PHASES),files=paths))
    print('done',counts,flush=True)


if __name__=='__main__':
    cmd = sys.argv[1]
    if cmd=='publish':
        steps = dict(preflight=['ready.json'])
        for phase in PHASES:
            steps['seal_'+phase] = [f'{phase}_{k}' for k in ('positions.parquet','panel.parquet','lock.json')]
        for phase in PHASES:
            steps['value_'+phase] = [f'{phase}_{k}' for k in ('weeks.parquet','cases.parquet','values.json')]
        steps['report'] = ['summary.json','cases.parquet','matched.parquet']
        sources = (audit,stock.limits,stock.reference,stock,old,old.offline,old.offline.slim,old.offline.jack,
                   pair,pair.root_six,policy,app,flow)
        publish(Path(__file__),sys.argv[2],inputs,steps,
                [read(audit.run(k)/'jobs.json')[-1]['id'] for k in NEEDS],
                protocol=PROTOCOL,deps=stock.fixed.deps()+[Path(m.__file__) for m in sources])
    elif cmd.startswith('seal_'):
        seal(cmd.split('_')[1])
    elif cmd.startswith('value_'):
        value(cmd.split('_')[1])
    else:
        dict(preflight=preflight,report=report)[cmd]()

"""Reproduce both ROOT portfolio paths and stress one-name-at-a-time limits."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

import name_capacity as policy
import root_pair as pair
import run_reserve_kit as old
from hybrid_persistent import OUT, ROOT, read, save, sha, publish

audit, book, marks, stock = old.audit, old.book, old.marks, old.stress
PROTOCOL = ROOT/'docs/research_20261214_pair_kit_protocol.md'
PHASES = old.PHASES
FULL = old.NAMES
PART = ('PULSE','SPLIT','JACK')
LITE = pair.LITE
RATES = {str(n):n for n in stock.limits.FRACTIONS}
SCENES = (*RATES,*policy.SCENARIOS)
SAMPLES = ('cash','first_validation','first_test','protected_short','different','last')
SIDE_KEY = ['date','arm','side','symbol']
NEEDS = ('plain_supply','dual_supply','jack_supply','root_kit','dual_lock','plain_kit','q1_december',
         'candidate_extension','reserve_kit','name_supply','day_root','lite_guard','lite_extension')


def inputs():
    files = old.inputs()
    files += audit.signed('day_root',['sessions.json'])
    parent = audit.run('day_root')
    signatures = read(parent/'sessions.json')
    assert len(signatures)==455 and max(signatures)==old.ALLOWED
    for day,h in signatures.items():
        p = parent/'sessions'/f'{day}.npz'
        assert p.resolve().parent==parent/'sessions' and sha(p)==h
        files.append(p)
    files += audit.signed('reserve_kit',[p+'_positions.parquet' for p in PHASES])
    files += audit.signed('name_supply',['cases.parquet']+
                 [f'{p}_{k}.parquet' for p in PHASES for k in ('screens','goals',*policy.SCENARIOS)])
    files += audit.signed('lite_guard',['validation_intents.parquet','validation_weekly.parquet',
                                        'validation_scenarios.parquet'])
    files += audit.signed('lite_extension',['positions.parquet','continuous_weekly.parquet'])
    files += [ROOT/'tests/test_root_pair.py']
    return list(dict.fromkeys(files))


def preflight():
    data = inputs()
    assert set(pair.RULES)==set(FULL)|{LITE}
    dates = [v['market']['date'] for p in PHASES for v in old.dated(p)]
    assert dates==sorted(read(audit.run('day_root')/'sessions.json'))
    save(OUT/'ready.json',dict(sources=len(data),phases=PHASES,scenarios=SCENES))


def panel(day):
    if day>old.ALLOWED:
        raise ValueError('requested a future week')
    p = audit.run('day_root')/'sessions'/f'{day}.npz'
    with np.load(p,allow_pickle=False) as z:
        return dict(close=z['close'],symbols=z['columns'].tolist(),
                    sessions=pd.DatetimeIndex(z['sessions']).strftime('%Y-%m-%d').tolist())


def build(item,prices,lite):
    m = item['market'].copy()
    if lite:
        m.pop('t2',None)
    return dict(version='pair/1',market=m,features=item['features'],
                through=prices['sessions'][-1] if prices is not None else None)


def error(a,b,tol=1.e-12):
    gap = float(np.max(np.abs(np.asarray(a)-np.asarray(b))))
    assert np.isfinite(gap) and gap<=tol, gap
    return gap


def as_text(d):
    return json.dumps(d,separators=(',',':'),allow_nan=False)


def decision(item,prices,models):
    m = item['market']
    answers,offers,shocks = zip(*(pair.explain(build(item,prices,b),prices,b,models) for b in (False,True)))
    plain,six = answers
    day = m['date']
    assert day==plain['date']==six['date'] and plain['active']==six['active']==m['active']
    row = dict(date=day,active=m['active'],shock_error=0.,head_error=0.)
    if m['active']:
        # Consume the previous solution only after independent pre-trade inference.
        previous = old.offline.explain(item,models)
        h = previous['decision']
        def parts(d):
            return [d['score'],*[r[k] for r in d['heads'] for k in ('long','short','bias','score')]]
        for result in answers:
            d = result['decision']
            assert d['main_long']==h['main_long'] and d['flips']==h['flips']
            assert [u['flip'] for u in d['omit']]==[u['flip'] for u in h['omit']]
            row['head_error'] = max(row['head_error'],error(parts(d),parts(h),1.e-10))
        ref = item['shock']
        px = pd.DataFrame(prices['close'],columns=prices['symbols']).ffill(limit=5)
        x = (px/px.shift()-1.).iloc[10:]
        short = x.T.fillna(x.median(axis=1)).loc[m['p6']].mean(axis=0).to_numpy()
        for i,q in enumerate(shocks):
            assert q['sessions']==ref['sessions'] and q['through']==ref['through']
            row['shock_error'] = max(row['shock_error'],error(q['long'],ref['long']),
                                      error(q['short'],short if i else ref['short']))
        f = six['facts']
        a,b = (shocks[1][k] for k in ('long','short'))
        ref6 = pair.core.guards(*((a,b) if h['main_long'] else (b,a)),f['slow_signed'])
        assert f['protect'][LITE]==ref6['protect']['SPLIT']
        d = plain['decision']
        row.update(score=d['score'],main_long=d['main_long'],flips=d['flips'],
                   heads=as_text(d['heads']),top=as_text(d['omit'][:5]),long=as_text(m['b0']),
                   short=as_text(offers[0]),risk=as_text(plain['facts']),lite_short=as_text(offers[1]),
                   lite_risk=as_text(f),lite_depth=ref6['protect']['DEPTH'])
    return row,answers,offers


def scenario_map(offer,flags,k):
    if k in RATES:
        return dict.fromkeys(offer,RATES[k]/100.)
    return {s:float(flags[s][k]) for s in offer}


def store_case(name,item,prices,offers,flags):
    p = OUT/'samples'
    p.mkdir(exist_ok=True)
    if prices is not None:
        np.savez_compressed(p/f'{name}.npz',**prices)
    for i,suffix in enumerate(('','_six')):
        save(p/f'{name}{suffix}.json',build(item,prices,bool(i)))
        save(p/f'{name}{suffix}_limit.json',scenario_map(offers[i],flags,'LIQUID'))
    return {str(f.relative_to(OUT)):sha(f) for f in p.glob(name+'*')}


def check(phase):
    meta = read(OUT/f'{phase}_lock.json')
    assert all(sha(OUT/k)==h for k,h in meta['files'].items())
    return meta


def seal(phase):
    assert read(OUT/'ready.json')['phases']==PHASES
    models = pair.core.weights(old.KIT/'weights')
    labels = pd.read_parquet(audit.run('name_supply')/f'{phase}_screens.parquet')
    masks = {k.strftime('%Y-%m-%d'):g.set_index('symbol')[list(policy.SCENARIOS)].to_dict('index')
             for k,g in labels.groupby('date')}
    done = set() if phase=='validation' else set(check('validation')['samples'])
    paths,examples,rows,targets = {},{},{},[]
    for item in old.dated(phase):
        m = item['market']
        day = m['date']
        assert day<=old.ALLOWED and day not in rows
        prices = panel(day) if m['active'] else None
        flags = masks.get(day,{})
        row,answers,offers = decision(item,prices,models)
        rows[day] = row
        tags = []
        if not m['active']:
            tags.append('cash')
        else:
            assert set(offers[0])==set(flags)
            tags.append('first_validation' if phase=='validation' else 'first_test')
            h = answers[1]['facts']['protect'][LITE]
            if h>0. and not row['main_long']:
                tags.append('protected_short')
            if abs(h-answers[0]['facts']['protect']['SPLIT'])>1.e-12:
                tags.append('different')
            if day==old.ALLOWED:
                tags.append('last')
        for key in tags:
            if key not in done:
                paths.update(store_case(key,item,prices,offers,flags))
                examples[key] = day
                done.add(key)
        for arm in pair.RULES:
            i = int(arm==LITE)
            scenarios = SCENES if arm in PART or i else tuple(RATES)
            for k in scenarios:
                cut = scenario_map(offers[i],flags,k)
                q = pair.limit(answers[i]['targets'][arm],offers[i],cut)
                for r in q['targets']:
                    targets.append((day,arm,k,r['side'],r['symbol'],r['weight']))
    assert len(rows)==PHASES[phase] and list(rows)==sorted(rows)
    data = pd.DataFrame(targets,columns=['date','arm','scenario','side','symbol','target'])
    data['date'] = pd.to_datetime(data.date)
    for k,frame in [('positions',data),('panel',pd.DataFrame(list(rows.values())))]:
        p = OUT/f'{phase}_{k}.parquet'
        save(p,frame)
        paths[p.name] = sha(p)
    save(OUT/f'{phase}_lock.json',dict(files=paths,samples=examples,count=len(data),
           head_error=max(r['head_error'] for r in rows.values()),shock_error=max(r['shock_error'] for r in rows.values())))
    print('sealed',phase,len(rows),len(data),examples,flush=True)


def lite_tables(phase):
    val = phase=='validation'
    base = audit.run('lite_guard' if val else 'lite_extension')
    def only(file):
        return pd.read_parquet(base/(file+'.parquet'),filters=[('arm','=',LITE)])
    positions = only('validation_intents' if val else 'positions')
    return positions[positions.target>0.].reset_index(drop=True),only(phase+'_weekly')


def expected(phase,base):
    uniform = pd.read_parquet(audit.run('reserve_kit')/f'{phase}_positions.parquet',
                              filters=[('mode','=','reserve')])
    names = audit.run('name_supply')
    separate = pd.read_parquet(names/f'{phase}_goals.parquet',
                               filters=[('mode','=','names'),('arm','in',['XBOTH','SPLIT','JACK'])])
    separate['arm'] = separate.arm.replace({'XBOTH':'PULSE'})
    flags = pd.read_parquet(names/f'{phase}_screens.parquet')
    for k in SCENES:
        if k in RATES:
            z = uniform.loc[uniform.percent.eq(RATES[k])]
            lite = stock.adjust(base,RATES[k])
        else:
            z = separate.loc[separate.scenario.eq(k)]
            lite = policy.shorten(base,flags,k)[0]
        yield k,z,lite


def as_indexed(f):
    v = f.loc[f.target>0.,SIDE_KEY+['target']].set_index(SIDE_KEY,verify_integrity=True).sort_index()
    return v.target


def reconcile(phase,data,base):
    assert set(data.scenario)==set(SCENES)
    proofs = []
    for k,prior,lite in expected(phase,base):
        a = as_indexed(data[data.scenario.eq(k)])
        b = pd.concat([as_indexed(prior),as_indexed(lite)],verify_integrity=True).sort_index()
        assert a.index.equals(b.index)
        gap = error(a,b)
        assert set(a.index.get_level_values('arm'))==set(FULL if k in RATES else PART)|{LITE}
        proofs.append(dict(phase=phase,scenario=k,positions=len(a),error=gap))
    assert sum(p['positions'] for p in proofs)==len(data)
    return proofs


def controls(phase,k):
    if k in RATES:
        parent = audit.run('plain_supply')
        table = pd.read_parquet(parent/'cases.parquet',filters=[('percent','=',RATES[k])])
        def weeks(name):
            return pd.read_parquet(parent/'ledger'/f'{phase}_{name}_{k}.parquet')
        split = 'CASH_SPLIT'
    else:
        parent = audit.run('name_supply')
        table = pd.read_parquet(parent/'cases.parquet',filters=[('scenario','=',k),('mode','=','names')])
        def weeks(name):
            return pd.read_parquet(parent/f'{phase}_{k}.parquet',filters=[('mode','=','names'),('arm','=',name)])
        split = 'SPLIT'
    return {key:(table[table.arm.eq(arm)].set_index(['n','fee'],verify_integrity=True),weeks(arm))
            for key,arm in [('base','BASE'),('split',split)]}


def score(row,z,control,draws):
    for name,(table,w) in control.items():
        n,fee = row['n'],row['fee']
        u = w[w.fee.eq(fee)].iloc[:n]
        ref = table.loc[n,fee]
        assert len(u)==len(z)==n and list(u.date)==list(z.date)
        for key,v in book.metrics(u).items():
            assert abs(ref[key]-v)<1.e-10,key
        q = stock.limits.relative(row,ref)
        diff = stock.limits.difference(z.net.to_numpy(),u.net.to_numpy(),draws)
        assert abs(diff['point']-q['bp'])<1.e-10
        if name=='base':
            row.update(stock.limits.classify(q))
        else:
            row['simple'] = all(x>=-v-1.e-10 for x,v in zip(q.values(),(2.,2.,.05,1.,1.),strict=True))
        for key,v in {**q,**diff}.items():
            row[name+'_'+key] = v


def evaluate(phase):
    check(phase)
    n0 = PHASES[phase]
    data = pd.read_parquet(OUT/f'{phase}_positions.parquet')
    dates = pd.DatetimeIndex(pd.read_parquet(OUT/f'{phase}_panel.parquet').date)
    base,original = lite_tables(phase)
    proofs = reconcile(phase,data,base)
    if phase=='continuous':
        parent = audit.run('q1_december')
        marks.RAW,marks.HFQ = parent/'raw.parquet',parent/'hfq.parquet'
        src = audit.run('candidate_extension')/'execution.parquet'
    else:
        src = book.frame_path(phase)
    tape = book.Tape(pd.read_parquet(src),dates)
    quotes = marks.market(tape)
    full = tape.dense(base)
    sign = np.sign((full[:,0]-full[:,1]).sum(1))
    samples = {n:book.blocks(n) for n in ([153] if phase=='validation' else [295,302])}
    results,ledger,errors = [],[],[]
    for k in SCENES:
        control = controls(phase,k)
        subset = data.loc[data.arm.eq(LITE)&data.scenario.eq(k),SIDE_KEY+['target']]
        target = tape.dense(subset)
        assert (sign*(target[:,0]-target[:,1]).sum(1)>=-1.e-12).all()
        paths = marks.paths(tape,quotes,target*tape.fill)
        for fee,rate in book.COSTS:
            w = tape.replay(target,fee,rate)
            assert len(w)==n0
            errors.append(book.assert_same(w,stock.reference.sparse(subset,tape.raw,fee,rate)))
            w['net_missing20'] = tape.replay(target,fee,rate,penalty=.2).net
            if k=='100':
                prior = original[original.fee.eq(fee)]
                errors.extend([book.assert_same(w,prior),error(w.net_missing20,prior.net_missing20)])
                for col in ('entry_at','exit_at','borrow_days','missing','close_fallback'):
                    np.testing.assert_array_equal(w[col].to_numpy(),prior[col].to_numpy())
            ledger.append(w.assign(arm=LITE,fee=fee,scenario=k,buy=target[:,0].sum(1),sell=target[:,1].sum(1)))
            path = marks.account(tape,paths,w)
            for n,draws in samples.items():
                z = w.iloc[:n]
                m = marks.limits(path[path.date<=z.date.iloc[-1]])
                row = dict(phase=phase,scenario=k,arm=LITE,fee=fee,n=n,**book.metrics(z),mark=m['dd'],
                           peak=m['peak'],trough=m['trough'],recovery=m['recovery'],
                           fraction=float(target[:n,1].sum()/full[:n,1].sum()),
                           filled_flips=int((sign[:n]*(z.long_w-z.short_w).to_numpy()<-1.e-12).sum()),
                           target_cash=float(1.-target[:n].sum((1,2)).mean()),gross_bp=z.gross_ret.mean()*1.e4,
                           trade_bp=z.trading_cost.mean()*1.e4,borrow_bp=z.borrow_cost.mean()*1.e4)
                assert row['mark']>=row['dd']-1.e-12
                score(row,z,control,draws)
                results.append(row)
        print('repriced',phase,k,flush=True)
    save(OUT/f'{phase}_weeks.parquet',pd.concat(ledger,ignore_index=True))
    save(OUT/f'{phase}_cases.parquet',pd.DataFrame(results))
    save(OUT/f'{phase}_checks.json',dict(weekly_error=max(errors),targets=proofs))


def report():
    parts = [check(p) for p in PHASES]
    checks = [read(OUT/f'{p}_checks.json') for p in PHASES]
    samples = {k:d for meta in parts for k,d in meta['samples'].items()}
    assert set(samples)==set(SAMPLES)
    data = pd.concat([pd.read_parquet(OUT/f'{p}_cases.parquet') for p in PHASES],ignore_index=True)
    assert len(data)==54 and not data.duplicated(['n','fee','scenario']).any()
    result = {}
    for k,g in data.groupby('scenario'):
        assert len(g)==6
        result[k] = {key:int(g[key].sum()) for key in ('full','risk','simple')}
    save(OUT/'cases.parquet',data)
    files = {k:h for meta in parts for k,h in meta['files'].items()}
    files.update({p.name:sha(p) for p in OUT.iterdir() if p.suffix in ('.json','.parquet')
                  and p.stem not in ('jobs','manifest','summary')})
    save(OUT/'summary.json',dict(observations=sum(PHASES.values()),samples=samples,scenarios=result,
         verdicts={k:bool(data[k].all()) for k in ('full','risk','simple')},cases=len(data),
         positions=sum(p['count'] for p in parts),head_error=max(p['head_error'] for p in parts),
         shock_error=max(p['shock_error'] for p in parts),
         position_error=max(r['error'] for p in checks for r in p['targets']),
         week_error=max(p['weekly_error'] for p in checks),files=files))
    print('verified',len(data),'cases, counts',result,flush=True)


if __name__=='__main__':
    cmd = sys.argv[1]
    if cmd=='publish':
        stages = dict(preflight=['ready.json'])
        for phase in PHASES:
            stages['seal_'+phase] = [phase+'_'+s for s in ('positions.parquet','lock.json','panel.parquet')]
        for phase in PHASES:
            stages['value_'+phase] = [phase+'_'+s for s in ('weeks.parquet','checks.json','cases.parquet')]
        stages['report'] = ['cases.parquet','summary.json']
        needs = [read(audit.run(k)/'jobs.json')[-1]['id'] for k in NEEDS]
        modules = (audit,stock.limits,stock.reference,stock,old,old.offline,old.offline.slim,old.offline.jack,
                   pair,pair.root_six,policy)
        publish(Path(__file__),sys.argv[2],inputs,stages,needs,protocol=PROTOCOL,
                deps=stock.fixed.deps()+[Path(m.__file__) for m in modules])
    elif cmd.startswith('seal_'):
        seal(cmd.split('_')[1])
    elif cmd.startswith('value_'):
        evaluate(cmd.split('_')[1])
    else:
        dict(preflight=preflight,report=report)[cmd]()

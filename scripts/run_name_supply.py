"""Freeze stock-specific scenarios before opening the existing pricing tapes."""
from pathlib import Path
from itertools import islice
import json
import sys

import numpy as np
import pandas as pd

import name_capacity as policy
import stock_supply as stock
from hybrid_persistent import ROOT, OUT, O, save, sha, read, publish

audit, book, marks = stock.a, stock.book, stock.marks
PROTOCOL = ROOT/'docs/research_20261214_name_supply_protocol.md'
PHASES = dict(validation=153, continuous=302)
ORIGIN = {'BASE':'plain','XBUDGET':'plain','SPLIT':'plain','XBOTH':'dual','JACK':'jack'}
KIT = audit.run('root_kit')
EXTRA = audit.run('dual_lock')/'sealed/extension.json'
PAIRS = [('HALF','uniform')] + [(s,m) for s in policy.SCENARIOS for m in policy.MODES]


def old_file(phase, name):
    original = name if name in stock.CONTROLS else 'CASH_'+name
    return Path('ledger')/f'{phase}_{original}_50.parquet'


def materials():
    paths, needs = [], []
    for group in sorted(set(ORIGIN.values())):
        cfg, src, requirements = stock.material(group)
        paths += src
        needs += requirements
        tag = group + '_supply'
        paths += audit.signed(tag, ['cases.parquet'])
        needs.append(tag + '_' + audit.run(tag).name + '_report')
        db = audit.run(tag)
        for name, key in ORIGIN.items():
            if key != group:
                continue
            assert name in cfg['arms']
            for phase in PHASES:
                rel = old_file(phase, name)
                assert sha(db/rel) == read(db/'summary.json')['files'][str(rel)]
                paths.append(db/rel)
    paths += audit.signed('root_kit', ['validation.npz','test.npz'])
    paths += audit.signed('dual_lock', ['locked.json'])
    lock = read(EXTRA.parents[1]/'summary.json')
    key = str(EXTRA.relative_to(EXTRA.parents[1]))
    assert sha(EXTRA) == lock['files'][key] == lock['components'][key]
    paths.extend([EXTRA,ROOT/'tests/test_name_capacity.py'])
    needs += ['root_kit_a001_report','dual_lock_a001_report']
    return list(dict.fromkeys(paths)), list(dict.fromkeys(needs))


def observations(phase):
    p = KIT/('validation.npz' if phase=='validation' else 'test.npz')
    with np.load(p, allow_pickle=False) as f:
        obs = json.loads(f['observations'].tobytes())
    if phase == 'continuous':
        obs.extend(islice(read(EXTRA), 7))
    dates, basket = [], {}
    for row in obs:
        m = row['market']
        day = pd.Timestamp(m['date'])
        dates.append(day)
        if m['active']:
            basket[day] = m['p6'],m['t2']
    dates = pd.DatetimeIndex(dates)
    assert dates.is_monotonic_increasing and dates.is_unique and len(dates)==PHASES[phase]
    assert len(basket) == (140 if phase=='validation' else 302) and dates.max()<=audit.END[302]
    return dates,basket


def panels(extended):
    folder = audit.run('q1_december')
    p,q = ((folder/'raw.parquet',folder/'hfq.parquet') if extended else (marks.RAW,marks.HFQ))
    def unpack(file, col):
        frame = pd.read_parquet(file, columns=['date','symbol',col],
                filters=[('date','<=',audit.END[302] if extended else audit.ORIGINAL)])
        return frame.pivot(index='date',columns='symbol',values=col).sort_index()
    flow = unpack(p,'amount')
    close = unpack(q,'close')
    assert flow.index.equals(close.index) and flow.columns.equals(close.columns)
    assert len(flow.columns)==580
    return flow,close


def positions(phase):
    frames = []
    for group in sorted(set(ORIGIN.values())):
        cfg = stock.spec(group)
        source = (audit.run(cfg['study'])/'validation_intents.parquet' if phase == 'validation'
                  else audit.run(cfg['source'])/'positions.parquet')
        columns = ['date','arm','side','symbol','target']
        keys = [name for name, tag in ORIGIN.items() if tag==group]
        f = pd.read_parquet(source,columns=columns,filters=[('arm','in',keys)])
        frames.append(f)
    df = pd.concat(frames,ignore_index=True)
    goals = df.loc[df.target.gt(0.)].reset_index(drop=True)
    assert set(goals.arm)==set(ORIGIN)
    return goals


def preflight():
    paths, _ = materials()
    for phase in PHASES:
        goals = positions(phase)
        dates,basket = observations(phase)
        for arm, x in goals.groupby('arm'):
            assert set(x.date)==set(basket)
            assert arm in ORIGIN
            for day, group in x[x.side.eq(-1)].groupby('date'):
                p,t = basket[day]
                assert set(group.symbol)==(set(p) if arm=='BASE' else set(p)|set(t))
            half = policy.shorten(x, None, 'HALF')[0]
            expected = stock.adjust(x, 50)
            np.testing.assert_allclose(half.target, expected.target, rtol=0., atol=1.e-12)
    save(OUT/'ready.json',dict(inputs=len(paths),phases=PHASES,accounts=ORIGIN,design=PAIRS))


def seal():
    assert read(OUT/'ready.json')['accounts']==ORIGIN
    earlier = panels(False)
    later = panels(True)
    hashes = {}
    for phase in PHASES:
        dates, basket = observations(phase)
        rows = []
        for i,(day,(p,t)) in enumerate(basket.items()):
            a,b = earlier if day <= audit.ORIGINAL else later
            current = policy.screen(day,p,t,a,b)
            if i in (0,21,101,200,294,295,len(basket)-1):
                assert current == policy.screen(day,p,t,a.loc[:day],b.loc[:day])
            rows.extend(current)
        table = pd.DataFrame(rows)
        assert (table.through<=table.date).all()
        goals = positions(phase)
        details, targets = [], []
        for scenario in ('HALF',*policy.SCENARIOS):
            picked, uniform, proof = policy.shorten(goals,table,scenario)
            details.append(proof.assign(scenario=scenario))
            for mode,frame in zip(policy.MODES,(picked,uniform)):
                if (scenario,mode) in PAIRS:
                    targets.append(frame.assign(scenario=scenario,mode=mode))
            print(phase, scenario,'targets frozen',flush=True)
        for stem,frame in [('screens',table),('amounts',pd.concat(details,ignore_index=True)),
                           ('goals',pd.concat(targets,ignore_index=True))]:
            path = OUT/f'{phase}_{stem}.parquet'
            save(path,frame)
            hashes[path.name] = sha(path)
    save(OUT/'target_lock.json',dict(files=hashes))


def assert_seal():
    ledger = read(OUT/'target_lock.json')['files']
    assert len(ledger)==6 and all(sha(OUT/p)==h for p,h in ledger.items())
    return ledger


def replay(phase, scenario):
    assert_seal()
    dates,_ = observations(phase)
    if phase == 'continuous':
        parent = audit.run('q1_december')
        marks.RAW,marks.HFQ = parent/'raw.parquet', parent/'hfq.parquet'
        raw = pd.read_parquet(audit.run('candidate_extension')/'execution.parquet')
    else:
        raw = pd.read_parquet(book.frame_path(phase))
    tape = book.Tape(raw, dates)
    quotes = marks.market(tape)
    goals = positions(phase)
    restrictions = pd.read_parquet(OUT/f'{phase}_screens.parquet')
    by_name, by_total, _ = policy.shorten(goals, restrictions, scenario)
    sealed = pd.read_parquet(OUT/f'{phase}_goals.parquet', filters=[('scenario','=',scenario)])
    plans = [('uniform',by_total)] if scenario=='HALF' else list(zip(policy.MODES,[by_name,by_total]))
    ledger, rows, checks = [], [], []
    match = {}
    for mode, plan in plans:
        locked = sealed.loc[sealed['mode'].eq(mode),plan.columns]
        pd.testing.assert_frame_equal(locked.reset_index(drop=True),plan,check_exact=True)
        for name, group in ORIGIN.items():
            parent = goals[goals.arm.eq(name)]
            frame = plan[plan.arm.eq(name)]
            target, base = tape.dense(frame),tape.dense(parent)
            sign = np.sign((base[:,0]-base[:,1]).sum(1))
            assert ((target[:,0]-target[:,1]).sum(1)*sign>=-1.e-12).all()
            if name in match:
                np.testing.assert_allclose(target.sum(2),match[name],atol=1.e-12,rtol=0.)
            match[name] = target.sum(2)
            if scenario=='HALF':
                np.testing.assert_allclose(target,tape.dense(stock.adjust(parent,50)),atol=1.e-12,rtol=0.)
                ref = pd.read_parquet(audit.run(group+'_supply')/old_file(phase,name))
            tracks = marks.paths(tape,quotes,target*tape.fill)
            for fee,rate in book.COSTS:
                weekly = tape.replay(target,fee,rate)
                stress = tape.replay(target,fee,rate,penalty=.2)
                other = stock.reference.sparse(frame,tape.raw,fee,rate)
                checks.append(book.assert_same(weekly,other))
                if scenario=='HALF':
                    old = ref[ref.fee.eq(fee)]
                    checks.append(book.assert_same(weekly,old))
                    np.testing.assert_allclose(stress.net,old.net_missing20,atol=1.e-12,rtol=0.)
                mask = dict(arm=name,fee=fee,scenario=scenario,mode=mode)
                weekly = weekly.assign(net_missing20=stress.net,buy=target[:,0].sum(1),
                          sell=target[:,1].sum(1),unrestricted_sell=base[:,1].sum(1),**mask)
                ledger.append(weekly)
                path = marks.account(tape,tracks,weekly)
                for n in ([153] if phase=='validation' else [295,302]):
                    z = weekly.iloc[:n]
                    risks = marks.limits(path[path.date<=z.date.iloc[-1]])
                    flips = (sign[:n]*(z.long_w-z.short_w).to_numpy() < -1.e-12).sum()
                    vals = book.metrics(z)
                    assert risks['dd']>=vals['dd']-1.e-12 and vals['weeks']==n
                    rows.append(dict(**mask,**vals,n=n,mark=risks['dd'],peak=risks['peak'],trough=risks['trough'],
                             recovery=risks['recovery'],filled_flips=int(flips),
                             fraction=float(z.sell.sum()/z.unrestricted_sell.sum()),
                             target_cash=float(1.-(z.buy+z.sell).mean()),gross_bp=float(z.gross_ret.mean()*1.e4),
                             trade_bp=float(z.trading_cost.mean()*1.e4),borrow_bp=float(z.borrow_cost.mean()*1.e4)))
            print(phase,scenario,mode,name,'reconciled',flush=True)
    w = OUT/f'{phase}_{scenario}.parquet'
    save(w,pd.concat(ledger,ignore_index=True))
    save(w.with_suffix('.json'),dict(rows=rows,files={w.name:sha(w)},checks=checks))


def report():
    files = dict(assert_seal())
    files.update({p:sha(OUT/p) for p in ['ready.json','target_lock.json']})
    results = []
    errors = []
    for phase,n0 in PHASES.items():
        accounts, rows = {}, []
        for scenario in ('HALF',*policy.SCENARIOS):
            meta = OUT/f'{phase}_{scenario}.json'
            q = read(meta)
            errors.extend(q['checks'])
            rows.extend(q['rows'])
            files.update(q['files'])
            files[meta.name] = sha(meta)
            p = meta.with_suffix('.parquet')
            assert sha(p)==files[p.name]
            for key,v in pd.read_parquet(p).groupby(['scenario','mode','arm','fee']):
                assert key not in accounts and len(v)==n0 and v.date.is_unique and v.date.is_monotonic_increasing
                np.testing.assert_allclose(v.net,v.gross_ret-v.borrow_cost-v.trading_cost,atol=1.e-12,rtol=0.)
                accounts[key] = v
        assert len(accounts)==len(ORIGIN)*len(PAIRS)*2
        for n in ([153] if phase=='validation' else [295,302]):
            draws = book.blocks(n)
            for row in (d for d in rows if d['n']==n):
                scene,mode,name,fee = (row[k] for k in ['scenario','mode','arm','fee'])
                data = accounts[scene,mode,name,fee].iloc[:n]
                for key, x in book.metrics(data).items():
                    assert abs(row[key]-x)<1.e-12
                for label, control in [('base',(scene,mode,'BASE',fee)),('volume',(scene,'uniform',name,fee)),
                                       ('half',('HALF','uniform',name,fee))]:
                    alt = accounts[control].iloc[:n]
                    np.testing.assert_array_equal(data.date,alt.date)
                    if label=='volume':
                        np.testing.assert_allclose(data[['buy','sell']],alt[['buy','sell']],rtol=0.,atol=1.e-12)
                    diff = stock.limits.difference(data.net.to_numpy(),alt.net.to_numpy(),draws)
                    row.update({label+'_'+k:y for k,y in diff.items()})
                results.append(row)
    assert len(results)==len(ORIGIN)*len(PAIRS)*6
    idx = {(v['arm'],v['n'],v['fee'],v['scenario'],v['mode']):v for v in results}
    assert len(idx)==len(results)
    verdict = {}
    for arm in ORIGIN:
        if arm=='BASE':
            continue
        stress = {}
        for scenario in policy.SCENARIOS:
            cases = []
            for n in (153,295,302):
                for fee,_ in book.COSTS:
                    key = n,fee,scenario,'names'
                    diff = stock.limits.relative(idx[(arm,*key)], idx[('BASE',*key)])
                    cases.append(stock.limits.classify(diff))
            stress[scenario] = {k:sum(int(x[k]) for x in cases) for k in ('full','risk')}
        verdict[arm] = dict(scenarios=stress,
                           **{k:all(x[k]==6 for x in stress.values()) for k in ('full','risk')})
    frame = pd.DataFrame(results)
    path = OUT/'cases.parquet'
    save(path,frame)
    files[path.name] = sha(path)
    save(OUT/'summary.json',dict(cases=len(frame),checks=len(errors),error=max(errors),judgments=verdict,files=files))
    print('validated', len(results), 'cases', flush=True)


if __name__=='__main__':
    action = sys.argv[1]
    if action=='publish':
        files, needs = materials()
        stages = dict(preflight=['ready.json'],seal=['target_lock.json']+
            [f'{phase}_{k}.parquet' for phase in PHASES for k in ('goals','amounts','screens')])
        for phase in PHASES:
            for scene in ('HALF',*policy.SCENARIOS):
                tag = f'{phase}_{scene.lower()}'
                stages[tag] = [f'{phase}_{scene}.{suffix}' for suffix in ('json','parquet')]
        stages['report'] = ['cases.parquet','summary.json']
        deps = stock.fixed.deps()+[Path(m.__file__) for m in (stock,audit,stock.limits,stock.reference,policy)]
        publish(Path(__file__),sys.argv[2],lambda:files,stages,needs,deps=deps,protocol=PROTOCOL)
    elif action in ('preflight','seal','report'):
        dict(preflight=preflight,seal=seal,report=report)[action]()
    else:
        batch,key = action.split('_')
        replay(batch,key.upper())

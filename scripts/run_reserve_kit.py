"""Reconstruct pre-trade targets for two locate policies and compare frozen settlement."""
from pathlib import Path
import json
from importlib.util import module_from_spec, spec_from_file_location
from itertools import islice
import sys

import numpy as np
import pandas as pd

import root_offline as offline
import stock_supply as stress
from hybrid_persistent import ROOT,OUT,O,sha,read,save,publish

audit,marks,book = stress.a,stress.marks,stress.book
PROTOCOL = ROOT/'docs/research_20261214_reserve_kit_protocol.md'
KIT = O/'root_kit_v1/a001'
DUAL = O/'dual_lock_v1/a001'
PHASES = dict(validation=153,continuous=302)
NAMES = dict(PULSE=('dual','XBOTH'),DEPTH=('plain','DEPTH'),UNION=('plain','UNION'),
             SPLIT=('plain','SPLIT'),JACK=('jack','JACK'))
SAMPLE = ('cash','first_validation','first_test','protected_short','jack_extra')
ALLOWED = '2026-11-27'


def named(arm,mode):
    group,label = NAMES[arm]
    return group,('CASH_' if mode=='reserve' else '')+label


def frozen(group):
    """Execute the archived validator belonging to the account's own signed batch."""
    base = audit.run(group+'_supply')
    src = base/'source/stock_supply.py'
    assert sha(src)==read(base/'manifest.json')['files'][str(src)]
    spec = spec_from_file_location(group+'_supply_script',src)
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.spec(group)==stress.spec(group)
    return mod


def inputs():
    files = audit.signed('root_kit',['validation.npz','test.npz'])
    files += audit.signed('dual_lock',['locked.json'])
    extension = DUAL/'sealed/extension.json'
    hashes = read(DUAL/'summary.json')
    assert sha(extension)==hashes['files'][str(extension.relative_to(DUAL))]==hashes['components'][str(extension.relative_to(DUAL))]
    files.append(extension)
    meta = read(KIT/'summary.json')['files']
    for s,h in offline.slim.WEIGHTS.items():
        p = KIT/'weights'/f's{s}.json'
        assert sha(p)==h==meta[str(p.relative_to(KIT))]
        files.append(p)
    for group in sorted({g for g,_ in NAMES.values()}):
        tag = group+'_supply'
        cfg = frozen(group).spec(group)
        dest = audit.run(tag)
        files += audit.signed(tag,['cases.parquet'])
        check = read(dest/'summary.json')
        assert check['design']==cfg
        files += audit.signed(cfg['study'],['validation_intents.parquet','validation_weekly.parquet'])
        files += audit.signed(cfg['source'],['positions.parquet','continuous_weekly.parquet'])
        for rel,digest in check['files'].items():
            if rel.startswith('ledger'):
                p = dest/rel
                assert sha(p)==digest
                files.append(p)
        files.append(ROOT/f'docs/research_20261214_{tag}_results.md')
        for mod in (stress,stress.reference,stress.limits,book,marks):
            src = dest/'source'/Path(mod.__file__).name
            assert sha(src)==read(dest/'manifest.json')['files'][str(src)]
            if mod is not stress or group!='plain':
                assert sha(src)==sha(Path(mod.__file__))
            files.append(src)
    files += audit.signed('matched_portfolio',['validation_weekly.parquet','validation_intents.parquet'])
    files += audit.signed('candidate_extension',['execution.parquet'])
    files += audit.signed('q1_december',data=True)
    files += book.locked(book.BENCH/'manifest.json',book.frame_path('validation'))
    files += book.locked(audit.run('plain_supply')/'manifest.json',marks.RAW,marks.HFQ,marks.CAL)
    return list(dict.fromkeys(files))


def request(case):
    m = case['market']
    fields = ['date','active']+(['b0','p6','t2','trend'] if m['active'] else [])
    assert m['date']<=ALLOWED
    return dict(version='plain/1',market={k:m[k] for k in fields},features=case['features'],shock=case['shock'])


def dated(phase):
    p = KIT/('validation.npz' if phase=='validation' else 'test.npz')
    assert sha(p)==read(KIT/'summary.json')['files'][p.name]
    with np.load(p,allow_pickle=False) as f:
        events = json.loads(f['observations'].tobytes())
        values = {s:f[f'x{s}'] for s in offline.slim.SEEDS}
    j = 0
    for q in events:
        if q['market']['active']:
            q['features'].update({f'x{s}':v[j].tolist() for s,v in values.items()})
            j += 1
        yield request(q)
    assert all(j==len(z) for z in values.values())
    if phase=='continuous':
        for case in islice(read(DUAL/'sealed/extension.json'),7):
            yield request(case)


def preflight():
    files = inputs()
    assert set(offline.RULES)==set(NAMES) and offline.LEVELS==stress.limits.FRACTIONS
    for long in (0.,.07,.25,.75,.98,1.):
        rows = [dict(symbol='same',side=k,weight=w) for k,w in [(1,long),(-1,1.-long)] if w]
        for pct in offline.LEVELS:
            v = offline.adjust(rows,pct,'reserve')
            a,b = stress.capacity(long,1.-long,pct)
            assert not v['reversed'] and abs(a-v['long'])<1.e-12 and abs(b-v['short'])<1.e-12
    save(OUT/'ready.json',dict(sources=len(files),arms=offline.RULES,rows=30))


def seal(phase):
    matrices,events,samples = [],[],{}
    models = offline.slim.weights(KIT/'weights')
    previous = set() if phase=='validation' else set(stamped('validation')['files'])
    for item in dated(phase):
        ans = offline.explain(item,models)
        day,active = ans['date'],ans['active']
        assert day<=ALLOWED
        trigger = ['first_validation' if phase=='validation' else 'first_test'] if active else ['cash']
        if active:
            protection = ans['facts']['protect']
            if not ans['decision']['main_long'] and protection['SPLIT']>0.:
                trigger.append('protected_short')
            if protection['JACK']>protection['SPLIT']+1.e-12:
                trigger.append('jack_extra')
        for tag in trigger:
            if tag not in samples and tag+'.json' not in previous:
                samples[tag] = item
        for arm in offline.RULES:
            for mode in offline.MODES:
                for pct in offline.LEVELS:
                    reply = offline.execute(ans,arm,pct,mode,0)
                    l,s = reply['long'],reply['short']
                    events.append((pd.Timestamp(day),arm,mode,pct,active,reply['reversed'],reply['neutral'],l,s))
                    matrices.extend((pd.Timestamp(day),arm,mode,pct,r['side'],r['symbol'],r['weight']) for r in reply['targets'])
    positions = pd.DataFrame(matrices,columns=['date','arm','mode','percent','side','symbol','target'])
    calendar = pd.DataFrame(events,columns=['date','arm','mode','percent','active','reversed','neutral','long','short'])
    assert not positions.duplicated(list(positions.columns[:-1])).any()
    assert not calendar.duplicated(list(calendar.columns[:4])).any()
    assert len(calendar)==50*PHASES[phase] and calendar.date.is_monotonic_increasing
    assert not calendar.loc[calendar['mode']=='reserve','reversed'].any()
    # The validation lock takes precedence if an example is triggered more than once.
    signed = {}
    for tag,item in [('positions',positions),('events',calendar)]:
        dest = OUT/f'{phase}_{tag}.parquet'
        save(dest,item)
        signed[dest.name] = sha(dest)
    for tag,item in samples.items():
        path = OUT/(tag+'.json')
        save(path,item)
        signed[path.name] = sha(path)
    save(OUT/f'{phase}_lock.json',dict(files=signed,positions=len(positions),events=len(calendar)))
    print(phase,'locked',len(positions),len(calendar),flush=True)


def stamped(phase):
    meta = read(OUT/f'{phase}_lock.json')
    for src,digest in meta['files'].items():
        assert sha(OUT/src)==digest
    return meta


def evaluate(phase):
    stamped(phase)
    goals,events = [pd.read_parquet(OUT/f'{phase}_{n}.parquet') for n in ('positions','events')]
    examples,bookmarks = [],[]
    if phase=='continuous':
        data = audit.run('q1_december')
        marks.RAW,marks.HFQ = data/'raw.parquet',data/'hfq.parquet'
    engines = {g:frozen(g) for g in ('plain','dual','jack')}
    t,_,_ = engines['plain'].load_book(phase,stress.spec('plain'))
    quotes = marks.market(t)
    control = {}
    for g in ('plain','dual','jack'):
        _,f,_ = engines[g].load_book(phase,engines[g].spec(g))
        p = audit.run(g+'_supply')
        control[g] = (f,p,pd.read_parquet(p/'cases.parquet').set_index(['arm','n','fee','percent'],verify_integrity=True))
    key = ['date','arm','mode','percent']
    for (arm,mode,pct),block in events.groupby(key[1:],sort=True):
        assert list(block.date)==list(t.dates)
        source,name = named(arm,mode)
        prior,folder,table = control[source]
        original = prior.loc[prior.arm.eq(NAMES[arm][1])]
        module = engines[source]
        constrained = module.adjust(original,pct) if mode=='reserve' else module.limits.constrained(original,pct)
        raw = goals[goals.arm.eq(arm)&goals['mode'].eq(mode)&goals.percent.eq(pct)]
        actual = t.dense(raw)
        expected = t.dense(constrained)
        np.testing.assert_array_equal(actual>0.,expected>0.)
        stock_error = float(np.max(abs(actual-expected)))
        assert stock_error<=1.e-12
        np.testing.assert_allclose(actual.sum(2),block[['long','short']].to_numpy(),rtol=0.,atol=1.e-12)
        signs = np.sign((t.dense(original)[:,0]-t.dense(original)[:,1]).sum(1))
        np.testing.assert_array_equal(signs*(actual[:,0]-actual[:,1]).sum(1)<-1.e-12,block['reversed'])
        path = marks.paths(t,quotes,actual*t.fill)
        ref = pd.read_parquet(folder/'ledger'/f'{phase}_{name}_{pct}.parquet')
        for fee,rate in book.COSTS:
            ref_w = ref[ref.fee==fee].reset_index(drop=True)
            w = t.replay(actual,fee,rate)
            w['net_missing20'] = t.replay(actual,fee,rate,penalty=.2).net
            assert len(w)==len(ref_w)==PHASES[phase]
            for col in ['date','entry_at','exit_at','borrow_days','missing','close_fallback']:
                np.testing.assert_array_equal(w[col].to_numpy(),ref_w[col].to_numpy())
            fields = [*book.CHECKS,'net_missing20']
            errors = (w[fields]-ref_w[fields]).abs().max()
            assert np.isfinite(errors).all() and errors.max()<=1.e-12
            series = marks.account(t,path,w)
            bookmarks.append(dict(phase=phase,arm=arm,mode=mode,pct=pct,fee=fee,rows=len(raw),days=len(w),
                               target=stock_error,**errors.to_dict()))
            for n in ([153] if phase=='validation' else [295,302]):
                z = w.iloc[:n]
                daily = series[series.date<=z.date.iloc[-1]]
                dd = marks.limits(daily)['dd']
                target = int(block['reversed'].iloc[:n].sum())
                filled = int((signs[:n]*(z.long_w-z.short_w).to_numpy()<-1.e-12).sum())
                row = dict(**book.metrics(z),mark=dd,target_flips=target,filled_flips=filled,
                           target_cash=float(1.-actual[:n].sum((1,2)).mean()),cash=float(1.-(z.long_w+z.short_w).mean()),
                           gross_bp=z.gross_ret.mean()*1.e4,borrow_bp=z.borrow_cost.mean()*1.e4,
                           trade_bp=z.trading_cost.mean()*1.e4)
                expected_row = table.loc[(name,n,fee,pct)]
                err = max(abs(v-expected_row[k]) for k,v in row.items())
                assert np.isfinite(err) and err<=1.e-9
                examples.append(dict(phase=phase,arm=arm,mode=mode,pct=pct,n=n,fee=fee,metric_error=err,
                                     source=source,alias=name,**row))
        print('verified',phase,arm,mode,pct,flush=True)
    save(OUT/f'{phase}_checks.parquet',pd.DataFrame(bookmarks))
    save(OUT/f'{phase}_verified.parquet',pd.DataFrame(examples))


def report():
    for p in PHASES:
        stamped(p)
    d = pd.concat([pd.read_parquet(OUT/f'{p}_checks.parquet') for p in PHASES])
    q = pd.concat([pd.read_parquet(OUT/f'{p}_verified.parquet') for p in PHASES])
    assert len(q)==300 and len(d)==200 and not q.duplicated(['n','arm','mode','pct','fee']).any()
    assert q.loc[q['mode'].eq('reserve'),'target_flips'].sum()==0
    assert q.loc[q.pct.eq(100),'filled_flips'].sum()==0
    checked = {}
    models = offline.slim.weights(KIT/'weights')
    for k in SAMPLE:
        p = OUT/(k+'.json')
        if p.exists():
            case = read(p)
            results = {mode:offline.run(case,models,'JACK' if k=='jack_extra' else 'SPLIT',0,mode)
                       for mode in offline.MODES}
            assert results['basic']['date']==results['reserve']['date']<=ALLOWED
            if k=='protected_short':
                assert results['basic']['reversed'] and results['reserve']['neutral'] and not results['reserve']['targets']
            save(OUT/(k+'_result.json'),results)
            checked[k] = results['basic']['date']
    files = {p.name:sha(p) for p in OUT.iterdir() if p.suffix in ('.json','.parquet')
             and p.stem not in ('manifest','jobs','summary')}
    save(OUT/'summary.json',dict(combinations=len(q),ledgers=len(d),account_weeks=int(d.days.sum()),
         positions=int(d['rows'].sum()//2),observations=sum(PHASES.values()),samples=checked,
         peak_week_error=float(d[[*book.CHECKS,'net_missing20']].max().max()),
         peak_position_error=float(d.target.max()),peak_metrics_error=float(q.metric_error.max()),files=files))
    print('full roundtrip verified',len(q),'combinations',flush=True)


if __name__=='__main__':
    stage = sys.argv[1]
    if stage=='publish':
        jobs = dict(preflight=['ready.json'])
        for phase in PHASES:
            jobs['seal_'+phase] = [phase+'_'+tag for tag in ('lock.json','positions.parquet','events.parquet')]
        for phase in PHASES:
            jobs['value_'+phase] = [phase+'_'+tag for tag in ('checks.parquet','verified.parquet')]
        jobs['report'] = ['summary.json']
        needs = [read(audit.run(k)/'jobs.json')[-1]['id'] for k in (
            'plain_supply','dual_supply','jack_supply','root_kit','dual_lock','plain_kit','q1_december','candidate_extension')]
        modules = (audit,stress.limits,stress.reference,stress,offline,offline.slim,offline.jack)
        publish(Path(__file__),sys.argv[2],inputs,jobs,needs,protocol=PROTOCOL,
                deps=stress.fixed.deps()+[Path(m.__file__) for m in modules])
    elif stage.startswith('seal_'):
        seal(stage.split('_')[1])
    elif stage.startswith('value_'):
        evaluate(stage.split('_')[1])
    else:
        dict(preflight=preflight,report=report)[stage]()

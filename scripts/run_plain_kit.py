"""Independent stateless ROOT reconstruction. No access to recent or unpriced targets."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

import continuation_account as audit
import root_slim as module
from hybrid_persistent import ROOT,OUT,read,sha,save,publish

SOURCE = audit.run('root_kit')
REFERENCE = audit.run('plain_guard')
MATCH = audit.run('matched_loss')
FOLDER = ROOT/'docs/evidence'
PROTOCOL = ROOT/'docs/research_20261214_plain_kit_protocol.md'
PHASES = dict(validation=153,test=295)
EXAMPLES = ('first_validation','first_test','both_risks','one_risk')
book = audit.book


def inputs():
    paths = audit.signed('root_kit',[f'{p}{suffix}' for p in PHASES for suffix in ('.npz','_replay.jsonl')])
    paths += audit.signed('plain_guard',[f'{p}_{k}.parquet' for p in PHASES
                         for k in ('intents','scenarios','weekly')])
    paths += audit.signed('matched_loss',[f'{p}_scenarios.parquet' for p in PHASES])
    for p in PHASES:
        files = [f'{p}_{k}_{f}.parquet' for k in module.RULES for f,_ in book.COSTS]
        paths += book.locked(REFERENCE/'summary.json',*[REFERENCE/k for k in files])
        paths += book.locked(book.BENCH/'manifest.json',book.frame_path(p))
    hashes = read(SOURCE/'summary.json')['files']
    for s in module.SEEDS:
        p = SOURCE/'weights'/f's{s}.json'
        assert sha(p)==hashes[str(p.relative_to(SOURCE))]==module.WEIGHTS[s]
        paths.append(p)
    return paths+[ROOT/f'docs/research_20261214_{k}_results.md' for k in ('plain_guard','root_kit')]


def items(phase):
    p = SOURCE/f'{phase}.npz'
    assert sha(p)==read(SOURCE/'summary.json')['files'][p.name]
    with np.load(p,allow_pickle=False) as f:
        a = json.loads(f['observations'].tobytes())
        arrays = {s:f[f'x{s}'] for s in module.SEEDS}
    assert len(a)==PHASES[phase]
    i = 0
    for row in a:
        q = row['market']
        m = {k:q[k] for k in ('date','active')}
        if m['active']:
            m.update({k:q[k] for k in ('b0','p6','t2','trend')})
            row['features'].update({f'x{s}':x[i].tolist() for s,x in arrays.items()})
            i += 1
        assert m['date']<='2026-10-09'
        yield dict(version='plain/1',market=m,features=row['features'],shock=row['shock'])
    assert all(len(v)==i for v in arrays.values())


def verify_drops(request,response,models):
    """Physically remove one row at a time and pool again. Different from the sum shortcut."""
    expected = {r['symbol']:r['score_without'] for r in response['decision']['omit']}
    inputs = request['features']
    scores = []
    for s,p in models.items():
        vectors = np.asarray(inputs[f'x{s}'])
        pooled = []
        for i in range(50):
            rest = np.delete(vectors,i,axis=0)
            pooled.append([rest[rest[:,-1]==side].mean(0) for side in (1.,-1.)])
        scores.append(module.leg_values(np.asarray(pooled),p).sum(1)+p['output.bias'][0])
    values = np.mean(scores,axis=0)
    errors = np.abs(values-[expected[k] for k in inputs['symbols']])
    assert errors.max()<1.e-10
    return float(errors.max())


def compact(d,record):
    decision,facts = record['decision'],record['facts']
    q = dict(date=record['date'],active=record['active'])
    if record['active']:
        long,short,_,_ = module.baskets(d['market'])
        for name,basket in [('long',long),('short',short)]:
            q[name] = json.dumps(basket,separators=(',',':'))
        q.update(score=decision['score'],main_long=decision['main_long'],flips=decision['flips'],
                 risk= json.dumps(facts,separators=(',',':')),
                 top=json.dumps(decision['omit'][:5],separators=(',',':')),
                 heads=json.dumps(decision['heads'],separators=(',',':')))
    return q


def replay(phase):
    models = module.weights(SOURCE/'weights')
    previous = ''
    rows,lines,examples = [],[],{}
    high = 0.
    for i,d in enumerate(items(phase)):
        record = module.step(d,models)
        assert previous<record['date']==d['market']['date']
        previous = record['date']
        if record['active']:
            high = max(high,verify_drops(d,record,models))
            examples.setdefault('first_'+phase,d)
            h = record['facts']['protect']
            if phase=='test':
                count = sum(h[k]>1.e-12 for k in ('DEPTH','PULSE'))
                if count:
                    examples.setdefault('both_risks' if count==2 else 'one_risk',d)
        rows.append(compact(d,record))
        lines.append(json.dumps(record,separators=(',',':'),allow_nan=False))
        if i%50==0:
            print(phase,'completed',i,flush=True)
    expected = ['first_validation'] if phase=='validation' else list(EXAMPLES[1:])
    assert set(examples)==set(expected) and len(lines)==PHASES[phase]
    p = OUT/f'{phase}_sealed.jsonl'
    tmp = p.with_suffix('.partial')
    tmp.write_text('\n'.join(lines)+'\n',encoding='utf8',newline='\n')
    tmp.replace(p)
    save(OUT/f'{phase}_panel.parquet',pd.DataFrame(rows))
    for name,case in examples.items():
        save(OUT/f'{name}.json',case)
    files = [p,OUT/f'{phase}_panel.parquet',*[OUT/f'{name}.json' for name in sorted(examples)]]
    save(OUT/f'{phase}_seal.json',dict(sha={p.name:sha(p) for p in files},omissions=high))


def reconcile(phase):
    lock = read(OUT/f'{phase}_seal.json')
    assert all(sha(OUT/k)==v for k,v in lock['sha'].items())
    original = [json.loads(line) for line in (SOURCE/f'{phase}_replay.jsonl').read_text('utf8').splitlines()]
    result = [json.loads(line) for line in (OUT/f'{phase}_sealed.jsonl').read_text('utf8').splitlines()]
    direct = pd.read_parquet(MATCH/f'{phase}_scenarios.parquet',filters=[('arm','=','ROOT')]).set_index('date')
    orig = pd.read_parquet(REFERENCE/f'{phase}_scenarios.parquet').set_index(['date','arm'],verify_integrity=True)
    assert len(orig)==4*sum(z['active'] for z in result)
    err = dict(omissions=lock['omissions'],original=0.,score=0.,risk=0.,stocks=0.,pnl=0.,nav=0.)
    diagnostics = []
    trades = []
    for a,b in zip(original,result,strict=True):
        assert a['date']==b['date'] and a['active']==b['active']
        date = pd.Timestamp(b['date'])
        if not b['active']:
            assert b['decision'] is None and all(not q for q in b['targets'].values())
            continue
        base,model = a['decision'],b['decision']
        assert base['choose_long']==model['main_long']==bool(direct.at[date,'choose_long'])
        for u,v in zip(base['heads'],model['heads'],strict=True):
            assert u['seed']==v['seed'] and u['step']==v['step']
            err['score'] = max(err['score'],*[abs(u[k]-v[k]) for k in ('score','long','short','bias')])
            err['original'] = max(err['original'],abs(v['score']-direct.at[date,f"score_{v['seed']}"]))
        assert len(model['omit'])==50
        diagnostics.append(dict(date=b['date'],long=model['main_long'],score=model['score'],flips=model['flips']))
        q = b['facts']
        for arm,h in q['protect'].items():
            row = orig.loc[(date,arm)]
            assert q['through'][:10]==str(row.through)[:10] and row.main_long==model['main_long']
            check = [q['slow_signed'],q['five']['observed'],q['five']['limit'],q['twenty']['observed'],
                     q['twenty']['limit'],q['loss'],q['budget'],h]
            ref = [row.slow_signed,row.d5,row.q5,row.d20,row.q20,row.loss,row.cap,row.hedge]
            err['risk'] = max(err['risk'],float(np.max(np.abs(np.subtract(check,ref)))))
            trades.extend((date,arm,r['side'],r['symbol'],r['weight']) for r in b['targets'][arm])
    assert err['score']<1.e-10 and err['original']<4.e-6 and err['risk']<1.e-12,err
    keys = ['date','arm','side','symbol']
    holdings = pd.DataFrame(trades,columns=keys+['target'])
    prior = pd.read_parquet(REFERENCE/f'{phase}_intents.parquet')
    prior = prior[prior.arm.isin(module.RULES)&prior.target.gt(0.)]
    left,right = [d.set_index(keys,verify_integrity=True).target.sort_index() for d in (holdings,prior)]
    assert left.index.equals(right.index)
    err['stocks'] = float((left-right).abs().max())
    assert err['stocks']<1.e-12
    data = pd.read_parquet(book.frame_path(phase))
    original = pd.read_parquet(REFERENCE/f'{phase}_weekly.parquet')
    timeline = pd.DatetimeIndex([z['date'] for z in result])
    live = timeline[[z['active'] for z in result]]
    assert live.equals(timeline[-len(live):])
    # Only the leading ineligible weeks have no holdings. Their net P&L and fees must all be zero.
    for k in module.RULES:
        g = holdings[holdings.arm.eq(k)].drop(columns='arm')
        for fee,rate in book.COSTS:
            prior = original[original.arm.eq(k)&original.fee.eq(fee)]
            assert timeline.equals(pd.DatetimeIndex(prior.date))
            cash = prior[~prior.date.isin(live)]
            assert (cash[book.CHECKS+['net_missing20']].to_numpy()==0.).all()
            nav = pd.read_parquet(REFERENCE/f'{phase}_{k}_{fee}.parquet')
            assert nav.time.is_monotonic_increasing and nav.time.is_unique
            w = nav[nav.node.eq('week')]
            assert timeline.equals(pd.DatetimeIndex(w.date))
            for impact,field,mark in ((0.,'net','nav'),(.2,'net_missing20','nav_missing20')):
                table = audit.manual(g,data,fee,rate,impact)
                ref = prior[prior.date.isin(live)]
                assert live.equals(pd.DatetimeIndex(table.date))
                if not impact:
                    err['pnl'] = max(err['pnl'],book.assert_same(table,ref))
                err['pnl'] = max(err['pnl'],float(np.max(np.abs(table.net.to_numpy()-ref[field].to_numpy()))))
                complete = np.r_[np.zeros(len(cash)),table.net.to_numpy()]
                err['nav'] = max(err['nav'],float(np.max(np.abs(w[mark].to_numpy()-np.cumprod(1.+complete)))))
                risk = float((1.-nav[mark]/nav[mark].cummax()).max())
                row, = [q for q in read(REFERENCE/'summary.json')['paths'] if q['phase']==phase
                        and q['period']=='all' and q['arm']==k and q['fee']==fee and q['stress']==bool(impact)]
                assert abs(risk-row['dd'])<1.e-12
        print('weekly and marked path',phase,k,flush=True)
    assert err['pnl']<1.e-12 and err['nav']<1.e-10,err
    details = pd.DataFrame(diagnostics)
    save(OUT/f'{phase}_audit.json',dict(weeks=len(result),active=len(details),flips=int(details.flips.sum()),
            unstable=int(details.flips.gt(0).sum()),decisions=4*len(result),orders=len(holdings),
            short=int((~details.long).sum()),error=err))


def preflight():
    inputs()
    model = module.weights(SOURCE/'weights')
    first = next(x for x in items('validation') if x['market']['active'])
    z = module.step(first,model)
    assert z==module.step(json.loads(json.dumps(first)),model)
    for bad in (dict(first,previous={}),dict(first,market=dict(first['market'],old_long=True)),
                dict(first,shock=dict(first['shock'],through='2030-01-01'))):
        try:
            module.step(bad,model)
        except ValueError:
            continue
        raise AssertionError('invalid input accepted')
    save(OUT/'ready.json',dict(arms=module.RULES,version='plain/1',hashes=module.WEIGHTS))


def report():
    reports = {p:read(OUT/f'{p}_audit.json') for p in PHASES}
    samples = {k:read(OUT/f'{k}.json')['market']['date'] for k in EXAMPLES}
    files = {}
    for p in PHASES:
        lock = read(OUT/f'{p}_seal.json')
        assert all(sha(OUT/k)==v for k,v in lock['sha'].items())
        files.update(lock['sha'])
        for n in ('audit','seal'):
            k = f'{p}_{n}.json'
            files[k] = sha(OUT/k)
    files['ready.json'] = sha(OUT/'ready.json')
    save(OUT/'summary.json',dict(reports=reports,samples=samples,files=files))
    print('reconciled',sum(q['orders'] for q in reports.values()),'nonzero stock targets',flush=True)


if __name__=='__main__':
    stage = sys.argv[1]
    if stage=='publish':
        steps = dict(preflight=['ready.json'])
        for phase in PHASES:
            examples = EXAMPLES[:1] if phase=='validation' else EXAMPLES[1:]
            steps['replay_'+phase] = [f'{phase}_sealed.jsonl',f'{phase}_panel.parquet',f'{phase}_seal.json',
                                     *[f'{k}.json' for k in examples]]
        for phase in PHASES:
            steps['check_'+phase] = [f'{phase}_audit.json']
        steps['report'] = ['summary.json']
        publish(Path(__file__),sys.argv[2],inputs,steps,['plain_guard_a001_report','root_kit_a001_report',
                'matched_loss_a001_report'],deps=audit.fixed.deps()+[Path(audit.__file__),Path(module.__file__)],
                protocol=PROTOCOL)
    elif '_' in stage:
        which,phase = stage.split('_')
        dict(replay=replay,check=reconcile)[which](phase)
    else:
        dict(preflight=preflight,report=report)[stage]()

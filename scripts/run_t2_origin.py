"""Reproduce the second short expert, with its own model package and frozen epoch identity."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

import run_rank_origin as first
from hybrid_persistent import O, ROOT, OUT, read, save, publish, sha

policy,book,audit = first.policy,first.book,first.audit
SEEDS = policy.SEEDS
PROTOCOL = ROOT/'docs/research_20261214_t2_origin_protocol.md'
LIB = O/'tail_t2_extension_v1/a001/source'
WEIGHTS = O/'t2_retrieve_v1/a001'
ARCHIVE = O/'p6_transfer_v1/a001'
MODEL = ARCHIVE/'book_inputs'
ORDERS = ARCHIVE/'book_results/T2'


def ids():
    q = {}
    for s in SEEDS:
        run = WEIGHTS/f's{s}'
        rule = read(run/'lock.json')
        assert rule['seed']==s and len(set(rule['short_epochs']))==len(rule['short_epochs'])==3
        q['P6',s] = dict(run=run,head=MODEL/f'head-{s}.pt',epochs=rule['short_epochs'])
    return q


def inputs():
    source = audit.run('rank_origin')
    files = audit.signed('rank_origin',['source_panels.npz','calendar.parquet','ready.json','market_check.parquet'])
    files += audit.signed('day_root',['sessions.json'])
    files += audit.signed('december_book',['t2.parquet'])
    for mod in (first,policy,first.h,first.members,first.members.mix,audit):
        p = source/'source'/Path(mod.__file__).name
        assert sha(p)==sha(Path(mod.__file__))==read(source/'manifest.json')['files'][str(p)]
        files.append(p)
    files += book.locked(first.DEC/'manifest.json',*sorted((LIB/'quant_mvp').glob('*.py')))
    receipt = O/'t2_receipt_v1/a002/complete.json'
    const = read(receipt)
    assert const['raw_weeks']==304 and const['calendar_weeks']==297
    prev = ROOT/'docs/evidence/20261213_tail_t2_extension'
    assert read(prev/'archive.json')['manifest.json']==sha(LIB.parent/'manifest.json')==sha(prev/'manifest.json')
    files += [prev/'archive.json',prev/'manifest.json']+book.locked(LIB.parent/'manifest.json',receipt)
    for key,digest in const['files'].items():
        p = WEIGHTS/key
        assert sha(p)==digest
        files.append(p)
    for item in ids().values():
        run = item['run']
        for epoch in item['epochs']:
            assert sha(run/f'epoch_{epoch}.pt')==read(run/'lock.json')['checkpoint_sha256'][str(epoch)]
    files += [ARCHIVE/'delivery.json',ARCHIVE/'book_results/complete.json']
    assert sha(ARCHIVE/'book_results/complete.json')==read(ARCHIVE/'delivery.json')['portfolio']
    assert sha(ORDERS/'complete.json')==read(ARCHIVE/'book_results/complete.json')['arms']['T2']
    assert sha(MODEL/'complete.json')==read(ORDERS/'complete.json')['inputs']
    files += book.locked(MODEL/'complete.json',MODEL/'rules.json',*(v['head'] for v in ids().values()))
    files += book.locked(ORDERS/'complete.json',*(ORDERS/(k+'-rosters.parquet') for k in ('validation','history')))
    files += book.locked(source/'manifest.json',first.ids()['B0',42]['run']/'preprocessing.json',
                         first.REG,first.SPEC)
    return list(dict.fromkeys([*files,ROOT/'tests/test_stock_origin.py',
            ROOT/'docs/research_20261214_rank_origin_results.md',
            ROOT/'docs/research_20261213_tail_t2_extension_results.md']))


def load(fields):
    base = audit.run('rank_origin')
    p = base/'source_panels.npz'
    assert sha(p)==read(base/'ready.json')['panel']==read(base/'summary.json')['files'][p.name]
    with np.load(p,allow_pickle=False) as a:
        return {k:a[k].copy() for k in fields}


def net(item,epoch):
    return policy.network(LIB,item['run'],first.prep(item),epoch)


def preflight():
    paths = inputs()
    master = read(audit.run('rank_origin')/'summary.json')
    assert master['market']['eligibility']==master['market']['snapshot']==0
    panel = load(['stock','market','available','row'])
    original = first.prep(first.ids()['B0',42])
    assert read(MODEL/'rules.json')['features']==first.h.FEATURES
    checks = {}
    for (_,s),item in ids().items():
        p = first.prep(item)
        assert all(original[k]==p[k] for k in original)
        for e in item['epochs']:
            m = net(item,e)
            v = first.one(panel,m,0,'P6')
            np.testing.assert_array_equal(v,first.one(panel,m,0,'P6'))
            target = OUT/f'probe_{s}_{e}.npz'
            first.block(target,v)
            np.testing.assert_array_equal(v,first.block(target,None))
            checks[target.name] = sha(target)
        print('T2 warmup',s,flush=True)
    assert len(checks)==15
    save(OUT/'ready.json',dict(probes=checks,inputs=len(paths),days=len(first.calendar())))


def score(s):
    item = ids()['P6',s]
    cert = read(OUT/'ready.json')
    panel = load(['stock','market','available','row'])
    where = OUT/'pieces'/str(s)
    where.mkdir(parents=True,exist_ok=True)
    scores,blocks = [],{}
    for e in item['epochs']:
        m = net(item,e)
        source = OUT/f'probe_{s}_{e}.npz'
        assert sha(source)==cert['probes'][source.name]
        parts = []
        for start in range(0,len(panel['row']),first.SLICE):
            p = where/f'e{e}_{start:03d}.npz'
            idx = range(start,min(start+first.SLICE,len(panel['row'])))
            v = None if p.with_suffix('.json').exists() else np.stack([first.one(panel,m,i,'P6') for i in idx])
            a = first.block(p,v)
            assert a.shape==(len(idx),580)
            np.testing.assert_array_equal(np.isfinite(a),panel['available'][panel['row'][list(idx)]])
            if start==0:
                np.testing.assert_array_equal(a[0],first.block(source,None))
            if idx[-1]==len(panel['row'])-1:
                np.testing.assert_array_equal(a[-1],first.one(panel,m,-1,'P6'))
            blocks[p.name] = sha(p)
            parts.append(a)
            print('T2',s,e,idx[-1]+1,flush=True)
        scores.append(np.concatenate(parts))
    dest = OUT/f'scores_T2_{s}.npz'
    first.zipped(dest,score=np.stack(scores),epochs=np.array(item['epochs']))
    save(dest.with_suffix('.json'),dict(score=sha(dest),pieces=blocks,epochs=item['epochs']))


def columns():
    values = []
    for s in SEEDS:
        p = OUT/f'scores_T2_{s}.npz'
        q = read(p.with_suffix('.json'))
        assert q['score']==sha(p)
        with np.load(p,allow_pickle=False) as src:
            assert src['epochs'].tolist()==q['epochs']==ids()['P6',s]['epochs']
            values.append(src['score'])
    result = np.stack(values,axis=1).transpose(2,1,0,3)
    assert result.shape==(442,5,3,580)
    return result


def rank(data):
    indices = ['dates','names','features','eligible','amount']
    f = load(indices)
    q,b = first.produce('P6',data,f,first.models('P6',ids()))
    return q.assign(side='T2'),b.assign(side='T2')


def seal():
    q,b = rank(columns())
    proof = {}
    for k,d in [('ranks',q),('sealed',b)]:
        p = OUT/(k+'.parquet')
        save(p,d)
        proof[p.name] = sha(p)
    save(OUT/'lock.json',proof)


def report():
    lock = read(OUT/'lock.json')
    assert all(sha(OUT/k)==v for k,v in lock.items())
    raw = columns()
    values,fresh = rank(raw)
    pd.testing.assert_frame_equal(fresh,pd.read_parquet(OUT/'sealed.parquet'),check_exact=True)
    pd.testing.assert_frame_equal(values,pd.read_parquet(OUT/'ranks.parquet'),check_exact=True)
    days = first.calendar()
    source = []
    for key in ('validation','history'):
        x = pd.read_parquet(ORDERS/(key+'-rosters.parquet'),
                 filters=[('leg','=','SHORT'),('control','=','HYBRID'),('side','=',-1)])
        source.append(x[['date','symbol','rank']])
    q = pd.read_parquet(first.DEC/'t2.parquet',filters=[('date','>',first.HISTORY),('date','<=',first.END)])
    source.append(q[['date','symbol','position']].rename(columns={'position':'rank'}))
    ref = {k:f.sort_values('rank').symbol.tolist() for k,f in pd.concat(source).groupby('date')}
    assert set(ref)==set(days)
    f = load(['dates','names','features','eligible','amount'])
    hold = (days.year>=2021)&(days<=pd.Timestamp('2026-10-30'))
    dates = days[hold]
    assert len(dates)==298
    samples,terms = [],[]
    for (_,seed),entry in ids().items():
        file = entry['run']/'history.parquet'
        z = pd.read_parquet(file,columns=['date','symbol','epoch','available','score'],
                            filters=[('epoch','in',entry['epochs'])])
        assert np.array_equal(z.available,np.isfinite(z.score))
        z['date'] = pd.to_datetime(z.date)
        q = z[z.date.isin(days)].pivot(index=first.h.KEY,columns='epoch',values='score').sort_index()
        assert q.index.equals(pd.MultiIndex.from_product([dates,f['names']]))
        v = q[entry['epochs']].to_numpy(dtype=float).reshape(len(dates),580,3).transpose(0,2,1)
        samples.append(v)
        for j,e in enumerate(entry['epochs']):
            x,y = raw[hold,SEEDS.index(seed),j],v[:,j]
            joint = np.isfinite(x)&np.isfinite(y)
            err = np.abs(x-y)
            terms.append(dict(seed=seed,epoch=e,days=len(dates),count=int(joint.sum()),
                        missing=int((np.isfinite(x)!=np.isfinite(y)).sum()),max_error=float(err[joint].max()),
                        above=int((err>2.e-5+1.e-4*np.abs(y)).sum())))
    where = {k:v[hold] if k!='names' else v for k,v in f.items()}
    _,match = first.produce('P6',np.stack(samples,axis=1),where,first.models('P6',ids()))
    control = {d:v.symbol.tolist() for d,v in match.groupby('date')}
    checks = []
    for d,v in fresh.groupby('date'):
        actual,expected = v.symbol.tolist(),ref[d]
        assert len(set(actual))==len(set(expected))==10
        saved = control.get(d)
        checks.append(dict(date=d,phase=first.observed(d),changed=len(set(actual)-set(expected)),
             extra='|'.join(sorted(set(actual)-set(expected))),removed='|'.join(sorted(set(expected)-set(actual))),
             positions=sum(x!=y for x,y in zip(expected,actual,strict=True)),
             archive_diff=sum(x!=y for x,y in zip(expected,saved,strict=True)) if saved else -1,
             archive_change=len(set(saved)-set(expected)) if saved else -1))
    a,b = pd.DataFrame(terms),pd.DataFrame(checks)
    assert len(a)==15 and len(b)==442
    save(OUT/'score_check.parquet',a)
    save(OUT/'compare.parquet',b)
    roles = {k:dict(days=len(v),changed_days=int(v.changed.gt(0).sum()),changed_names=int(v.changed.sum()),
                   order_diff=int(v.positions.gt(0).sum()),archive_diff=int(v.archive_diff.gt(0).sum()),
                   archive_change=int(v.archive_change.gt(0).sum()),archive_checked=int(v.archive_diff.ge(0).sum()))
             for k,v in b.groupby('phase')}
    files = audit.fixed.stamp()
    for k,h in read(OUT/'ready.json')['probes'].items():
        assert sha(OUT/k)==h
        files[k] = h
    for s in SEEDS:
        p = OUT/f'scores_T2_{s}.npz'
        files[p.name] = sha(p)
        for name,h in read(p.with_suffix('.json'))['pieces'].items():
            q = OUT/'pieces'/str(s)/name
            assert sha(q)==h==read(q.with_suffix('.json'))['sha']
            for j in (q,q.with_suffix('.json')):
                files[str(j.relative_to(OUT))] = sha(j)
    meta = dict(roles=roles,score=dict(days=len(dates),rows=int(a['count'].sum()),max_error=float(a.max_error.max()),
                                 above=int(a.above.sum()),missing=int(a.missing.sum())),
             roster=not bool(a.missing.any() or b.changed.any() or b.archive_change.gt(0).any()),
             ordered=not bool(b.positions.gt(0).any()),matches=not bool(a.missing.any() or a.above.any()))
    save(OUT/'summary.json',dict(**meta,files=files))
    print('T2 completed',meta['roster'],meta['ordered'],meta['matches'],flush=True)


if __name__=='__main__':
    cmd = sys.argv[1]
    if cmd=='publish':
        jobs = dict(preflight=['ready.json'])
        for s in SEEDS:
            jobs[f'score_{s}'] = [f'scores_T2_{s}.npz',f'scores_T2_{s}.json']
        jobs.update(seal=['sealed.parquet','ranks.parquet','lock.json'],
                    report=['compare.parquet','score_check.parquet','summary.json'])
        needs = [read(audit.run(k)/'jobs.json')[-1]['id'] for k in
                 ('rank_origin','day_root','december_book')]
        needs.append(read(LIB.parent/'jobs.json')[-1]['id'])
        mods = (first,policy,first.h,audit,first.members,first.members.mix)
        publish(Path(__file__),sys.argv[2],inputs,jobs,needs,protocol=PROTOCOL,
                deps=audit.fixed.deps()+[Path(m.__file__) for m in mods])
    elif cmd.startswith('score_'):
        score(int(cmd[6:]))
    else:
        dict(preflight=preflight,seal=seal,report=report)[cmd]()

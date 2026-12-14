"""Attribution for all restarts without selecting a new account or opening new windows."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

import continuation_account as audit
import root_slim as slim
import sleeve_matrix as m
from hybrid_persistent import O,ROOT,OUT,read,save,sha,publish

fixed,book,marks = audit.fixed,m.book,m.marks
PROTOCOL = ROOT/'docs/research_20261214_sleeve_attribution_protocol.md'
PAIR = O/'root_pairs_v1/a001'
KIT = O/'root_kit_v1/a001'
BASE = O/'many_root_v1/a001'
WINDOWS = (153,295,255)


def inputs():
    paths = fixed.inputs()+audit.signed('many_root',['matched.parquet','differences.parquet'])
    paths += audit.signed('root_pairs',['frozen.json',*[p+'_scores.parquet' for p in fixed.PHASES]])
    paths += audit.signed('root_kit',[p+'.npz' for p in fixed.PHASES])
    for p in fixed.PHASES:
        paths += book.sources(p)
    for tag,modules in [('many_root',(slim,book,marks)),('plain_kit',(slim,))]:
        src = audit.run(tag)/'source'
        hashes = read(src.parent/'manifest.json')['files']
        for module in modules:
            old = src/Path(module.__file__).name
            assert sha(old)==sha(Path(module.__file__))==hashes[str(old)]
            paths.append(old)
    paths += book.locked(BASE/'manifest.json',marks.CAL,marks.RAW,marks.HFQ)
    return paths+[ROOT/f'docs/research_20261214_{k}_results.md' for k in
                 ('root_pairs','plain_guard','many_root','plain_kit')]


def sign_data(phase,active):
    meta = read(PAIR/'frozen.json')[phase]
    file = PAIR/(phase+'_scores.parquet')
    assert sha(file)==meta['sha'] and meta['dates']==active.index[active].strftime('%Y-%m-%d').tolist()
    rows = pd.read_parquet(file,filters=[('family','=','fresh')])
    assert len(rows)==78 and set(rows.slot)==set(m.SLOTS)
    flags = np.zeros((78,len(active)),bool)
    for j,slot in enumerate(m.SLOTS):
        g = rows[rows.slot==slot].sort_values('init')
        assert g.init.tolist()==list(range(1,40))
        scores = np.array([[float(z) for z in rec.split(',')] for rec in g.signals])
        assert scores.shape==(39,active.sum()) and np.isfinite(scores).all()
        np.testing.assert_array_equal(np.sum(scores<=0.,axis=1),g.short)
        flags[j*39:(j+1)*39,active.to_numpy()] = scores>0.
    return flags


def decoding(phase):
    roster,active = book.roster(phase)
    a = roster[roster.date.isin(active.index[active])][['date','symbol','side','equal']].copy()
    a = a.rename(columns={'equal':'original'})
    path = KIT/(phase+'.npz')
    assert sha(path)==read(KIT/'summary.json')['files'][path.name]
    with np.load(path,allow_pickle=False) as data:
        obs = json.loads(data['observations'].tobytes())
    assert len(obs)==len(active)
    adjusted = []
    budgets = {(k,b):np.zeros(len(active)) for k in m.GUARDS for b in (True,False)}
    eligible = {day:g for day,g in a.groupby('date')}
    for i,(day,valid) in enumerate(active.items()):
        market,shock = obs[i]['market'],obs[i]['shock']
        assert day==pd.Timestamp(market['date']) and valid==market['active']
        if not valid:
            continue
        g = eligible[day]
        long,short,_,_ = slim.baskets(market)
        assert set(long)==set(g[g.side==1].symbol) and set(market['p6'])==set(g[g.side==-1].symbol)
        for side,weights in [(1,long),(-1,short)]:
            adjusted.extend((day,name,side,v) for name,v in weights.items())
        r = market['trend']+.12*7./365.
        assert pd.Timestamp(shock['through'])<=day
        for flag,sign,x,y in [(True,1,'long','short'),(False,-1,'short','long')]:
            h = slim.guards(shock[x],shock[y],sign*r)['protect']
            assert h['SPLIT']==.5*(h['PULSE']+h['DEPTH']) and h['UNION']==max(h['PULSE'],h['DEPTH'])
            assert set(h)==set(m.GUARDS)
            for k,v in h.items():
                budgets[k,flag][i] = v
    b = pd.DataFrame(adjusted,columns=['date','symbol','side','adjusted'])
    legs = a.merge(b,on=['date','symbol','side'],validate='1:1',how='outer').fillna(0.)
    mass = legs.groupby(['date','side'])[['original','adjusted']].sum()
    assert len(mass)==2*int(active.sum())
    np.testing.assert_allclose(mass,1.,atol=1.e-10,rtol=0.)
    return active,legs,budgets


def preflight():
    inputs()
    ref = pd.read_parquet(BASE/'matched.parquet')
    assert len(ref)==1404 and not ref.duplicated(m.KEYS).any()
    assert len(m.ARMS)==12 and len(m.COMPS)==20
    x = np.array([[0.,.2,.1,.1],[0.,0.,0.,0.]])
    z = np.array([[False,True,False,True],[False,False,False,False]])
    np.testing.assert_allclose(m.match(x,z,np.array([False,True,True,True])),
                     np.array([[0.,.15,.1,.15],[0.,0.,0.,0.]]),atol=1.e-12,rtol=0.)
    save(OUT/'ready.json',dict(arms=m.ARMS,comparisons=m.COMPS,reference=sha(BASE/'matched.parquet'),
                                weeks=WINDOWS))


def lock(phase):
    active,legs,budgets = decoding(phase)
    signs = sign_data(phase,active)
    names = {}
    unit = OUT/(phase+'_legs.parquet')
    save(unit,legs)
    names[unit.name] = sha(unit)
    for n in ([153] if phase=='validation' else [295,255]):
        events = {k:v[:n] for k,v in budgets.items()}
        shares = m.plans(signs[:,:n],active.iloc[:n].to_numpy(),events)
        f = OUT/f'w{n}.npz'
        temp = f.with_suffix('.tmp')
        with temp.open('wb') as buf:
            np.savez_compressed(buf,shares=shares,signals=signs[:,:n],dates=active.index[:n].to_numpy())
        temp.replace(f)
        names[f.name] = sha(f)
        print('sealed',n,'weeks',shares.shape,flush=True)
    save(OUT/(phase+'_lock.json'),dict(files=names))


def price(n):
    phase = 'validation' if n==153 else 'test'
    key = read(OUT/(phase+'_lock.json'))['files']
    assert all(sha(OUT/k)==v for k,v in key.items())
    with np.load(OUT/f'w{n}.npz',allow_pickle=False) as data:
        shares,signals = data['shares'],data['signals']
        dates = pd.DatetimeIndex(data['dates'])
    assert dates.is_unique and dates.is_monotonic_increasing and len(dates)==n
    assert shares.shape==(len(m.ARMS),78,n)
    assert np.array_equal(shares[0].astype(bool),signals)
    tape = book.Tape(pd.read_parquet(book.frame_path(phase)),dates)
    quotes = marks.market(tape)
    legs = pd.read_parquet(OUT/(phase+'_legs.parquet'),filters=[('date','<=',dates[-1])])
    checks,rows = {},[]
    for fee,rate in book.COSTS:
        result = m.price(tape,shares,legs,quotes,fee,rate)
        checks[fee] = result
        for j,arm in enumerate(m.ARMS):
            for i in range(78):
                pattern = np.packbits(signals[i]).tobytes().hex()
                values = {k:v[j,i] for k,v in result[1].items()}
                rows.append(dict(slot=m.SLOTS[i//39],init=i%39+1,arm=arm,fee=fee,weeks=n,pattern=pattern,**values))
        print(n,fee,'new independent ledgers',len(rows),flush=True)
    data = pd.DataFrame(rows)
    assert sha(BASE/'matched.parquet')==read(OUT/'ready.json')['reference']
    reference = pd.read_parquet(BASE/'matched.parquet',filters=[('weeks','=',n)]).set_index(m.KEYS).sort_index()
    original = data[data.arm.isin(['U','B','SPLIT'])].copy()
    original['arm'] = original.arm.replace({'SPLIT':'S'})
    original = original.set_index(m.KEYS,verify_integrity=True).sort_index()
    assert original.index.equals(reference.index) and original.pattern.equals(reference.pattern)
    error = (original[m.MEASURES]-reference[m.MEASURES]).abs().max().to_dict()
    assert max(error.values())<1.e-9,error
    direct = m.individual(tape,shares,legs,quotes,checks)
    output = OUT/f'measures_{n}.parquet'
    save(output,data)
    save(OUT/f'proof_{n}.json',dict(source=sha(output),prior=len(reference),error=error,individual=direct))
    print(n,'maximum prior discrepancy',max(error.values()),direct,flush=True)


def report():
    proofs = {n:read(OUT/f'proof_{n}.json') for n in WINDOWS}
    assert all(sha(OUT/f'measures_{n}.parquet')==v['source'] for n,v in proofs.items())
    data = pd.concat([pd.read_parquet(OUT/f'measures_{n}.parquet') for n in WINDOWS],ignore_index=True)
    changes,sides = m.pairs(data)
    verdict,accepted = m.judge(changes)
    saved = pd.read_parquet(BASE/'differences.parquet')
    old = saved.replace({'pair':{'S-U':'SPLIT-U','S-B':'SPLIT-B'}})
    columns = ['pair','slot','init','fee','weeks']
    left = old.set_index(columns,verify_integrity=True).sort_index()
    right = changes.set_index(columns,verify_integrity=True).loc[left.index]
    np.testing.assert_allclose(left[m.COLUMNS[:5]],right[m.COLUMNS[:5]],atol=1.e-9,rtol=0.)
    for name,df in [('accounts',data),('changes',changes),('sides',sides),('admission',verdict)]:
        save(OUT/f'{name}.parquet',df)
    assert sum(v['prior'] for v in proofs.values())==1404
    assert sum(v['individual']['cases'] for v in proofs.values())==288
    signed = fixed.stamp()
    signed.update({f'w{n}.npz':sha(OUT/f'w{n}.npz') for n in WINDOWS})
    save(OUT/'summary.json',dict(proof=proofs,rows=len(data),comparisons=len(changes),
                              results=accepted,files=signed))
    print('records',len(data),'cross-slot support',[(k,v['full']['pass_both']) for k,v in accepted.items()],flush=True)


if __name__=='__main__':
    stage = sys.argv[1]
    if stage=='publish':
        jobs = dict(preflight=['ready.json'])
        for p in fixed.PHASES:
            jobs['lock_'+p] = [p+'_lock.json',p+'_legs.parquet',*(['w153.npz'] if p=='validation' else ['w295.npz','w255.npz'])]
        for n in WINDOWS:
            jobs[f'price_{n}'] = [f'measures_{n}.parquet',f'proof_{n}.json']
        jobs['report'] = ['summary.json','accounts.parquet','changes.parquet','sides.parquet','admission.parquet']
        publish(Path(__file__),sys.argv[2],inputs,jobs,[*fixed.NEEDS,'many_root_a001_report',
                'root_pairs_a001_report','plain_kit_a001_report','root_kit_a001_report'],
                deps=fixed.deps()+[Path(mod.__file__) for mod in (audit,m,slim)],protocol=PROTOCOL)
    elif stage.startswith('lock_'):
        lock(stage[5:])
    elif stage.startswith('price_'):
        price(int(stage[6:]))
    else:
        dict(preflight=preflight,report=report)[stage]()

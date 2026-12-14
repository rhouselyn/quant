"""Re-score actual stock selection models in frozen single-date CPU mode before reading rosters."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

import continuation_account as audit
import member_books as members
import stock_origin as policy
from hybrid_persistent import ROOT, O, OUT, publish, read, save, sha

book,h = audit.book,policy.h
PROTOCOL = ROOT/'docs/research_20261214_rank_origin_protocol.md'
DAY,DEC = (audit.run(k) for k in ('day_root','december_book'))
LIB = O/'optimizer_activation_v1/frozen_source/src'
REG = ROOT/'docs/evidence/20261123_combination_baseline/manifest.json'
SPEC = O/'p6_muon_seeds_v1/specs.json'
BEGIN,END = pd.Timestamp('2018-04-06'),pd.Timestamp('2026-11-27')
HISTORY = pd.Timestamp('2026-10-09')
GRID = pd.date_range('2000-01-07',END,freq='W-FRI')
SEEDS,SIDES = policy.SEEDS,policy.SIDES
PHASES = ('validation','test')
SLICE = 16


def calendar():
    session = pd.DatetimeIndex(read(DAY/'sessions.json').keys())
    assert len(session)==455 and session.is_monotonic_increasing and session.is_unique
    use = session[session>=BEGIN]
    assert len(use)==442 and use[0]==BEGIN and use[-1]==END and (use<=HISTORY).sum()==435
    return use


def ids():
    p6 = {i['seed']:i for i in read(REG)['stock_members']}
    specs = {r['seed']:r for r in read(SPEC) if r['arm']=='P6_MUON_SQRELU'}
    assert set(p6)==set(specs)==set(SEEDS)
    records = {}
    for s in SEEDS:
        name = f'research_B0_F0_s{s}_a1'
        base = (O/'dataset_v2/exploratory_F0/runs' if s==42 else O/'kit_transfer_seed_v1/runs'
                if s in (43,44) else O/f'rolling_anchor_seeds_v1/seed{s}/B0/encoder2018/runs')
        files = {phase:members.source(phase,s)[0] for phase in PHASES}
        records['B0',s] = dict(run=base/name,epochs=members.EPOCHS[s],files=files,lock=members.source('test',s)[1])
        ref = p6[s]
        src = specs[s]
        assert Path(src['run'])==ROOT/ref['run'] and Path(src['lock'])==ROOT/ref['selection']
        records['P6',s] = dict(run=ROOT/ref['run'],epochs=ref['short_epochs'],lock=ROOT/ref['selection'],
            files={p:Path(src[p+'_scores']) for p in PHASES},head=ROOT/ref['linear_heads'])
    return records


def inputs():
    files = members.dependencies()+audit.signed('member_rotation')
    files += audit.signed('day_root',['bars.json','input.npz','sessions.json'])
    files += audit.signed('december_book',['b0.parquet','p6.parquet','eligibility.parquet'])
    historical = DAY/'source/historical_inputs.py'
    assert sha(Path(h.__file__))==sha(historical)
    files += book.locked(DAY/'manifest.json',historical)
    for k,v in read(DAY/'bars.json').items():
        f = DAY/'bars'/k
        assert v==read(DAY/'summary.json')['files'][str(f.relative_to(DAY))]==sha(f)
        files.append(f)
    dep = [REG,SPEC,*sorted((LIB/'quant_mvp').rglob('*.py'))]
    for d in policy.VENUES.values():
        dep.extend(sorted((ROOT/'data'/d).glob('*Q*.json')))
    files += book.locked(DEC/'manifest.json',*dep)
    for p in PHASES:
        files += book.locked(book.BENCH/f'{p}.json',book.BENCH/f'{p}_orders.parquet')
        files += book.locked(book.BENCH/'manifest.json',book.frame_path(p))
    reg = read(REG)['files']
    for (side,s),item in ids().items():
        run,lock,epochs = item['run'],item['lock'],item['epochs']
        rule = read(lock)
        assert rule['seed']==s and len(epochs)==len(set(epochs))==3
        assert epochs==rule['long_epochs' if side=='B0' else 'short_epochs']
        files.append(lock)
        if side=='P6':
            net = item['head']
            validation = net.parent/'validation_lock.json'
            assert read(validation)['heads_sha256']==sha(net)
            for p in (net,validation,lock):
                assert sha(p)==reg[str(p.relative_to(ROOT))]
                files.append(p)
        for phase,f in item['files'].items():
            meta = f.with_suffix('.json')
            dst = read(meta)
            assert sha(f)==dst['scores_sha256'] and dst['stage']==phase
            if phase=='validation':
                assert sha(f)==rule['validation_scores_sha256']
            else:
                assert sha(lock)==dst['lock_sha256']
            files += [f,meta]
            for key,file in [('config','config.yaml'),('preprocessing','preprocessing.json')]:
                p = run/file
                assert sha(p)==dst[key+'_sha256']==rule[key+'_sha256']
                files.append(p)
            for e in epochs:
                p = run/f'epoch_{e}.pt'
                assert sha(p)==dst['checkpoint_sha256'][str(e)]
                if side=='P6':
                    assert sha(p)==reg[str(p.relative_to(ROOT))]
                files.append(p)
    return list(dict.fromkeys([*files,ROOT/'tests/test_stock_origin.py',
              ROOT/'docs/research_20261214_day_root_results.md',ROOT/'docs/research_20261214_member_rotation_results.md']))


def snapshots():
    groups = {}
    for venue,folder in policy.VENUES.items():
        lookup = {}
        for file in sorted((ROOT/'data'/folder).glob('*Q*.json')):
            if pd.Period(file.stem,freq='Q').end_time.normalize()>=END:
                continue
            s = read(file)
            published = s.get('meta',{}).get('szse_date') if venue=='SZ' else s.get('snap')
            if not published:
                continue
            actual = pd.Timestamp(str(published))
            if actual>=END:
                continue
            assert actual not in lookup
            lookup[actual] = {str(x).zfill(6) for x in s['rq' if venue=='SZ' else 'codes']}
        groups[venue] = lookup
    return groups


def zipped(p,**kwargs):
    tmp = p.with_suffix('.partial')
    with tmp.open('wb') as out:
        np.savez_compressed(out,**kwargs)
    tmp.replace(p)


def prep(item):
    return read(item['run']/'preprocessing.json')


def build():
    files = inputs()
    rules = ids()
    frozen = prep(rules['B0',42])
    for item in rules.values():
        v = prep(item)
        assert all(frozen[k]==v[k] for k in frozen)
    names = np.array(frozen['symbols'])
    dates = calendar()
    row = GRID.get_indexer(dates)
    assert row.min()>=939 and len(GRID)==1404
    raw = pd.concat([pd.read_parquet(DAY/'bars'/k,columns=h.KEY+h.FEATURES+['observed','amount','close'],
                     filters=[('date','<=',END)]) for k in sorted(read(DAY/'bars.json'))],ignore_index=True)
    f = raw.set_index(h.KEY,verify_integrity=True).sort_index()
    assert f.index.equals(pd.MultiIndex.from_product([GRID,names]))
    x = f[h.FEATURES].to_numpy().reshape(len(GRID),580,30)
    obs = f.observed.to_numpy(dtype=bool).reshape(len(GRID),580)
    amount,close = (f[k].unstack('symbol') for k in ('amount','close'))
    def calculate(end):
        m = h.market(close.iloc[:end],amount.iloc[:end])[h.MARKET].to_numpy()
        return policy.scaling(x[:end],obs[:end],m,frozen)
    stock,market,available = calculate(len(GRID))
    for n in (row[0]+1,row[199]+1,row[434]+1):
        for a,b in zip(calculate(n),(stock,market,available),strict=True):
            np.testing.assert_array_equal(a,b[:n])
    with np.load(DAY/'input.npz',allow_pickle=False) as old:
        prior = old['available'][:len(GRID)]
        assert not np.any(available&~prior)
        errors = {k:float(np.max(np.abs(v-old[k][:len(GRID)]))) for k,v in [('stock',stock),('market',market)]}
        errors['mask_changes'] = int((prior[row]!=available[row]).sum())
    eligible,latest = policy.shortlists(snapshots(),dates,names)
    origin = pd.DataFrame(dict(date=dates,available=available[row].sum(1),eligible=eligible.sum(1),**latest))
    assert (origin.available>=20).all() and (origin.eligible>=10).all()
    save(OUT/'calendar.parquet',origin)
    dest = OUT/'source_panels.npz'
    zipped(dest,stock=stock,market=market,available=available,names=names,row=row,amount=amount.to_numpy()[row],
           eligible=eligible,features=x[row],dates=dates.to_numpy())
    return dict(files=len(files),panel=sha(dest),calendar=sha(OUT/'calendar.parquet'),inputs=errors)


def load(fields,expected=None):
    p = OUT/'source_panels.npz'
    assert sha(p)==(expected or read(OUT/'ready.json')['panel'])
    with np.load(p,allow_pickle=False) as data:
        v = {k:data[k].copy() for k in fields}
    return v


def net_for(item,epoch):
    return policy.network(LIB,item['run'],prep(item),epoch)


def one(data,net,i,side):
    t = data['row'][i]
    return policy.scores(net,data['stock'][t-39:t+1],data['market'][t],data['available'][t],side)


def block(target,arr):
    proof = target.with_suffix('.json')
    if not proof.exists():
        zipped(target,values=arr)
        save(proof,dict(sha=sha(target)))
    assert sha(target)==read(proof)['sha']
    with np.load(target,allow_pickle=False) as src:
        a = src['values']
        if arr is not None:
            np.testing.assert_array_equal(a,arr)
    return a


def preflight():
    d = build()
    data = load(['stock','market','available','row'],d['panel'])
    identity = {}
    for (side,s),item in ids().items():
        for e in item['epochs']:
            model = net_for(item,e)
            z = one(data,model,0,side)
            x = one(data,model,0,side)
            np.testing.assert_array_equal(z,x)
            np.testing.assert_array_equal(np.isfinite(z),data['available'][data['row'][0]])
            name = f'probe_{side}_{s}_{e}'
            p = OUT/(name+'.npz')
            block(p,z)
            np.testing.assert_array_equal(block(p,None),z)
            identity[name] = sha(p)
        print('checked',side,s,len(item['epochs']),'epochs',flush=True)
    assert len(identity)==30
    d['probe'] = identity
    save(OUT/'ready.json',d)


def outputs(side,seed):
    return OUT/f'scores_{side}_{seed}.npz'


def score(side,s):
    item = ids()[side,s]
    cert = read(OUT/'ready.json')
    data = load(['stock','market','available','row'])
    directory = OUT/'pieces'/f'{side}_{s}'
    directory.mkdir(parents=True,exist_ok=True)
    all_scores,hashes = [],{}
    for e in item['epochs']:
        model = net_for(item,e)
        name = f'probe_{side}_{s}_{e}'
        assert sha(OUT/(name+'.npz'))==cert['probe'][name]
        parts = []
        for start in range(0,len(data['row']),SLICE):
            p = directory/f'e{e}_{start:03d}.npz'
            idx = range(start,min(start+SLICE,len(data['row'])))
            z = None if p.with_suffix('.json').exists() else np.stack([one(data,model,i,side) for i in idx])
            values = block(p,z)
            assert values.shape==(len(idx),580)
            np.testing.assert_array_equal(np.isfinite(values),data['available'][data['row'][list(idx)]])
            if start==0:
                np.testing.assert_array_equal(values[0],block(OUT/(name+'.npz'),None))
            if idx[-1]==len(data['row'])-1:
                np.testing.assert_array_equal(values[-1],one(data,model,-1,side))
            parts.append(values)
            hashes[p.name] = sha(p)
            print('scored',side,s,e,idx[-1]+1,flush=True)
        all_scores.append(np.concatenate(parts))
    dest = outputs(side,s)
    zipped(dest,score=np.stack(all_scores),epochs=np.array(item['epochs']))
    save(dest.with_suffix('.json'),dict(score=sha(dest),pieces=hashes,epochs=item['epochs']))


def models(side,all_ids):
    if side!='P6':
        return None
    return {s:torch.load(all_ids[side,s]['head'],map_location='cpu',weights_only=True)['short'] for s in SEEDS}


def columns(side,all_ids):
    inputs = []
    for s in SEEDS:
        p = outputs(side,s)
        proof = read(p.with_suffix('.json'))
        assert sha(p)==proof['score']
        with np.load(p,allow_pickle=False) as src:
            assert src['epochs'].tolist()==all_ids[side,s]['epochs']==proof['epochs']
            inputs.append(src['score'])
    a = np.stack(inputs,axis=1).transpose(2,1,0,3)
    assert a.shape==(442,5,3,580)
    return a


def produce(side,inputs,f,heads):
    names = f['names']
    output,positions = [],[]
    for i,z in enumerate(inputs):
        a,rank,ix = policy.rank(z,side,names,f['amount'][i],f['eligible'][i],f['features'][i],heads)
        day = pd.Timestamp(f['dates'][i])
        frame = pd.DataFrame(dict(date=day,symbol=names[a],side=side,total=rank.sum(0),
                               **{f'rank{s}':q for s,q in zip(SEEDS,rank,strict=True)}))
        output.append(frame)
        order = frame.sort_values(['total','symbol']).head(len(ix)).copy()
        assert list(order.symbol)==names[ix].tolist()
        positions.append(order.assign(rank=np.arange(1,len(ix)+1)))
    return pd.concat(output,ignore_index=True),pd.concat(positions,ignore_index=True)


def seal():
    info = ids()
    f = load(['dates','names','amount','eligible','features'])
    files,targets = {},[]
    for side in SIDES:
        a,q = produce(side,columns(side,info),f,models(side,info))
        p = OUT/f'ranks_{side}.parquet'
        save(p,a)
        files[p.name] = sha(p)
        targets.append(q)
    dest = OUT/'sealed.parquet'
    out = pd.concat(targets,ignore_index=True)
    assert len(out)==442*30 and not out.duplicated(['date','side','symbol']).any()
    save(dest,out)
    files[dest.name] = sha(dest)
    save(OUT/'sealed.json',dict(files=files,panel=sha(OUT/'source_panels.npz')))


def reference(side,selected,names,info):
    out = []
    expected = pd.MultiIndex.from_product([selected,names],names=h.KEY)
    for s in SEEDS:
        item = info[side,s]
        epochs = item['epochs']
        if side=='P6':
            check = sorted(set(epochs+read(item['lock'])['long_epochs']))
        else:
            check = epochs
        rows = []
        for phase,file in item['files'].items():
            q = pd.read_parquet(file,columns=h.KEY+['epoch','score'],filters=[('epoch','in',check)])
            q['date'] = pd.to_datetime(q.date)
            rows.append(q[q.date.isin(selected)])
        x = pd.concat(rows,ignore_index=True)
        matrix = x.pivot(index=h.KEY,columns='epoch',values='score').sort_index()
        assert matrix.index.equals(expected) and sorted(matrix.columns)==sorted(check)
        values = matrix.to_numpy()
        assert (np.isfinite(values)==np.isfinite(values[:,0:1])).all()
        out.append(matrix[epochs].to_numpy(dtype=float).reshape(len(selected),580,3).transpose(0,2,1))
    return np.stack(out,axis=1)


def targets():
    ref = {}
    for phase in PHASES:
        source = pd.read_parquet(book.BENCH/f'{phase}_orders.parquet')
        for (d,side),q in source[source.date>=BEGIN].groupby(['date','side']):
            ref[d,'B0' if side==1 else 'P6'] = q.sort_values('rank').symbol.tolist()
    for (side,k) in [('B0','b0'),('P6','p6')]:
        prefix = pd.read_parquet(DEC/f'{k}.parquet',filters=[('date','>',HISTORY),('date','<=',END)])
        for d,x in prefix.groupby('date'):
            ref[d,side] = x.sort_values('position' if side=='P6' else 'symbol').symbol.tolist()
    assert len(ref)==884 and {d for d,_ in ref}==set(calendar())
    return ref


def observed(day):
    return 'validation' if day.year<2021 else 'test' if day<=HISTORY else 'extension'


def market_check(f):
    dates,names = pd.DatetimeIndex(f['dates']),f['names']
    sources = [pd.read_parquet(book.frame_path(p),columns=h.KEY+['short_ok','amount','short_snapshot']) for p in PHASES]
    data = pd.concat(sources,ignore_index=True)
    cal = pd.read_parquet(OUT/'calendar.parquet').set_index('date')
    base = pd.read_parquet(DEC/'eligibility.parquet',columns=h.KEY+['short_ok','short_snapshot'])
    frame = pd.concat([data,base.loc[base.date.gt(HISTORY)]],ignore_index=True).set_index(h.KEY,verify_integrity=True)
    index = pd.MultiIndex.from_product([dates,names],names=h.KEY)
    frame = frame.loc[index]
    matched = (f['eligible']!=frame.short_ok.to_numpy().reshape(len(dates),-1)).sum(1)
    a = frame.amount.to_numpy().reshape(len(dates),-1)
    err = ~np.isclose(a,f['amount'],rtol=1.e-10,atol=1.e-10,equal_nan=True)
    err[dates>HISTORY] = False
    market = np.full((len(dates),len(names)),np.datetime64('NaT'),dtype='datetime64[ns]')
    for venue in policy.VENUES:
        ix = [j for j,n in enumerate(names) if n.split('.')[1].replace('SS','SH')==venue]
        market[:,ix] = pd.to_datetime(cal[venue]).to_numpy()[:,None]
    stamp = pd.to_datetime(frame.short_snapshot).to_numpy().reshape(market.shape)
    diff = (~((market==stamp)|(pd.isna(market)&pd.isna(stamp)))).sum(1)
    return pd.DataFrame(dict(date=dates,eligibility=matched,amount=err.sum(1),snapshot=diff))


def compare():
    lock = read(OUT/'sealed.json')
    assert all(sha(OUT/p)==v for p,v in lock['files'].items())
    f = load(['dates','names','amount','eligible','features'],lock['panel'])
    ref = targets()
    m = market_check(f)
    save(OUT/'market_check.parquet',m)
    expected = pd.read_parquet(OUT/'sealed.parquet')
    dates = calendar()
    history = dates[dates<=HISTORY]
    assert len(history)==435
    info,checks,rosters = ids(),[],[]
    for side in SIDES:
        heads = models(side,info)
        values = columns(side,info)
        all_rows,executed = produce(side,values,f,heads)
        pd.testing.assert_frame_equal(executed,expected[expected.side.eq(side)].reset_index(drop=True),check_exact=True)
        pd.testing.assert_frame_equal(all_rows,pd.read_parquet(OUT/f'ranks_{side}.parquet'),check_exact=True)
        actual = reference(side,history,f['names'],info)
        for period,where in [('validation',history.year<2021),('test',history.year>=2021)]:
            for j,s in enumerate(SEEDS):
                for l,e in enumerate(info[side,s]['epochs']):
                    y,x = actual[where,j,l],values[:len(history)][where,j,l]
                    joint = np.isfinite(x)&np.isfinite(y)
                    delta = np.abs(y-x)
                    checks.append(dict(phase=period,side=side,seed=s,epoch=e,count=int(joint.sum()),
                         observations=int(x.size),missing=int((np.isfinite(x)!=np.isfinite(y)).sum()),
                         max_error=float(delta[joint].max()),above=int((delta>2.e-5+1.e-4*np.abs(y)).sum())))
        _,backup = produce(side,actual,f,heads)
        saved = {d:v.symbol.tolist() for d,v in backup.groupby('date')}
        for d,v in executed.groupby('date'):
            q = v.symbol.tolist()
            r = ref[d,side]
            original = saved.get(d)
            assert len(r)==len(q) and len(set(r))==len(r)
            positional = side=='P6' or d<=HISTORY
            rosters.append(dict(date=d,phase=observed(d),side=side,size=len(r),edge=int(v.total.max()),
                 positions=sum(a!=b for a,b in zip(r,q,strict=True)) if positional else -1,
                 changed=len(set(q)-set(r)),extra='|'.join(sorted(set(q)-set(r))),
                 removed='|'.join(sorted(set(r)-set(q))),ordered=positional,
                 archive_change=len(set(original)-set(r)) if original else -1,
                 archive_positions=sum(a!=b for a,b in zip(r,original,strict=True)) if original else -1))
    save(OUT/'compare.parquet',pd.DataFrame(rosters))
    save(OUT/'score_check.parquet',pd.DataFrame(checks))
    print('compared',len(checks),len(rosters),flush=True)


def report():
    a,b,c = [pd.read_parquet(OUT/(k+'.parquet')) for k in ('score_check','market_check','compare')]
    assert len(a)==60 and len(b)==442 and len(c)==884 and not c.duplicated(['side','date']).any()
    assert int(a.observations.sum())==435*580*30
    err = {k:int(b[k].sum()) for k in ['amount','eligibility','snapshot']}
    roles = {}
    files = audit.fixed.stamp()
    for k,v in read(OUT/'ready.json')['probe'].items():
        p = OUT/(k+'.npz')
        assert sha(p)==v
        files[p.name] = v
    for side in SIDES:
        for s in SEEDS:
            p = outputs(side,s)
            q = read(p.with_suffix('.json'))
            assert sha(p)==q['score']
            files[p.name] = q['score']
            for n,v in q['pieces'].items():
                target = OUT/'pieces'/f'{side}_{s}'/n
                assert sha(target)==v==read(target.with_suffix('.json'))['sha']
                for piece in (target,target.with_suffix('.json')):
                    files[str(piece.relative_to(OUT))] = sha(piece)
        roles[side] = {}
        for phase,n in [('validation',140),('test',295),('extension',7)]:
            d = c[c.side.eq(side)&c.phase.eq(phase)]
            assert len(d)==n
            roles[side][phase] = dict(days=n,changed_days=int(d.changed.gt(0).sum()),
                changed_names=int(d.changed.sum()),order_tested=int(d.ordered.sum()),
                order_diff=int(d.positions.gt(0).sum()),archive_change=int(d.archive_change.gt(0).sum()),
                archive_diff=int(d.archive_positions.gt(0).sum()))
    files['source_panels.npz'] = sha(OUT/'source_panels.npz')
    assert files['source_panels.npz']==read(OUT/'ready.json')['panel']
    result = dict(roles=roles,market=err,score=dict(rows=int(a['count'].sum()),missing=int(a.missing.sum()),
                        above=int(a.above.sum()),max_error=float(a.max_error.max())),
                  roster=bool(not any(err.values()) and not a.missing.any() and not c.changed.any()
                              and not c.archive_change.gt(0).any()),
                  ordered=not bool(c.positions.gt(0).any()),matches=not bool(a.above.any() or a.missing.any()))
    save(OUT/'summary.json',dict(**result,files=files))
    print('result',result['roster'],result['ordered'],result['matches'],err,flush=True)


if __name__=='__main__':
    cmd = sys.argv[1]
    jobs = {f'score_{side}_{s}':(side,s) for side in SIDES for s in SEEDS}
    if cmd=='publish':
        stage = dict(preflight=['ready.json','source_panels.npz','calendar.parquet'])
        for name,(side,seed) in jobs.items():
            stage[name] = [f'scores_{side}_{seed}.npz',f'scores_{side}_{seed}.json']
        stage.update(seal=['sealed.json','sealed.parquet','ranks_B0.parquet','ranks_P6.parquet'],
            compare=['compare.parquet','score_check.parquet','market_check.parquet'],report=['summary.json'])
        needs = [read(audit.run(k)/'jobs.json')[-1]['id'] for k in ('day_root','december_book','member_rotation')]
        publish(Path(__file__),sys.argv[2],inputs,stage,needs,protocol=PROTOCOL,
                deps=audit.fixed.deps()+[Path(m.__file__) for m in (policy,h,audit,members,members.mix)])
    elif cmd in jobs:
        score(*jobs[cmd])
    else:
        dict(preflight=preflight,seal=seal,compare=compare,report=report)[cmd]()

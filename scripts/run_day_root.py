"""Raw historical feeds to single-date ROOT allocations. Compare after locking every date."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

import continuation_account as audit
import run_sleeve_factorial as fac
import root_week as week
import root_slim as slim
import root_jack as jack
import historical_inputs as h
from hybrid_persistent import O,OUT,ROOT,cached,publish,read,save,sha

PROTOCOL = ROOT/'docs/research_20261214_day_root_protocol.md'
OLD = O/'source_replay_v1/a002'
BOOK = O/'december_book_v1/a002'
LIB = BOOK/'old/builder/src'
Q1 = O/'q1_december_v1/a001'
KIT = O/'root_kit_v1/a001'
PANEL = ROOT/'data/sw_580_observed_features_2000_fri_path30'
RAW = ROOT/'data/sw_file_20/raw_ak2000'
Q = ROOT/'data/margin_eligibility'
HIST = pd.Timestamp('2026-10-09')
OVER = pd.Timestamp('2026-10-20')
LAST = pd.Timestamp('2026-10-23')
END = pd.Timestamp('2026-12-11')
WEEKS = pd.date_range('2000-01-07',END,freq='W-FRI')
EXTRA = WEEKS[WEEKS>HIST]
COLS = h.KEY+h.BARS+h.FEATURES+['observed']
PARENTS = ('source_replay','december_book','q1_december','root_kit','plain_guard','fragile_root',
           'plain_lock','jack_lock','dual_lock','many_root')
book,marks = audit.book,audit.marks
S = week.S
EPS = 1.e-12
DAILY_CHECKS = {'2018-04-06','2019-09-27','2019-10-11','2020-12-25','2024-02-09',
                '2024-02-23','2026-10-09','2026-10-16','2026-11-13','2026-12-11'}


def uni():
    u = pd.read_csv(PANEL/'universe.csv').set_index('symbol').sort_index()
    assert len(u)==580 and u.index.is_unique
    return u


def inputs():
    files = audit.signed('source_replay',['encoded_input.npz','features.json'])
    dep = [PANEL/'universe.csv',*(RAW/f'{n}.parquet' for n in uni().index),*sorted(Q.glob('*Q*.json')),
           *sorted((LIB/'quant_mvp').rglob('*.py'))]
    for s in S:
        dep.extend(week.params(O,s)/name for name in ('best.pt','config.yaml'))
    files += book.locked(OLD/'manifest.json',*dep)
    files += audit.signed('december_book',[name+'.parquet' for name in ('b0','p6','t2')])
    files += audit.signed('q1_december',data=True)
    files += book.locked(BOOK/'manifest.json',*[Q1/name for name in ('index.json','399317.json','raw.parquet','hfq.parquet')])
    files += audit.signed('many_root')
    files += book.locked(audit.run('many_root')/'manifest.json',marks.CAL,marks.RAW,marks.HFQ)
    for phase in fac.PHASES:
        files += book.locked(book.BENCH/f'{phase}.json',book.BENCH/f'{phase}_orders.parquet')
        files += book.locked(book.PURE/'complete.json',book.PURE/f'{phase}_events.parquet')
        files += book.locked(fac.T2/'complete.json',fac.file(phase,'rosters'))
    files += audit.signed('root_kit',['validation.npz','test.npz'])
    for s in S:
        p = KIT/'weights'/f's{s}.json'
        assert sha(p)==read(KIT/'summary.json')['files'][str(p.relative_to(KIT))]==slim.WEIGHTS[s]
        files.append(p)
    for name in ('plain_guard','fragile_root'):
        files += audit.signed(name,['validation_intents.parquet'])
    for name in ('plain_lock','jack_lock','dual_lock'):
        files += audit.signed(name,['locked.json'])
        base = audit.run(name)
        dest = base/'sealed'/('extension.json' if name=='dual_lock' else 'targets.parquet')
        meta = read(base/'summary.json')
        assert sha(dest)==meta['components'][str(dest.relative_to(base))]==meta['files'][str(dest.relative_to(base))]
        files.append(dest)
    return files+[ROOT/'docs/research_20261214_source_replay_results.md']


def calendar():
    a = pd.concat([book.roster(p)[1] for p in fac.PHASES]+[pd.Series(True,index=EXTRA)])
    assert a.index.is_unique and a.index.is_monotonic_increasing and len(a)==457 and a.sum()==444
    assert (WEEKS.get_indexer(a.index)>=week.CUT).all() and len(WEEKS)==1406 and len(EXTRA)==9
    return a


def eligible(day):
    quarter = str((day-pd.offsets.QuarterEnd(1)).to_period('Q'))
    if quarter=='2017Q4':
        assert not (Q/(quarter+'.json')).exists()
        return dict(quarter=quarter,rz=[],latest=None)
    z = read(Q/(quarter+'.json'))
    latest = max(pd.to_datetime(z['meta'][k],format='%Y%m%d') for k in ('sse_date','szse_date'))
    assert latest<day
    return dict(quarter=quarter,rz=sorted(set(z['rz'])),latest=latest.date().isoformat())


def supplement():
    filters = [('date','>=',OVER),('date','<=',END)]
    hf = pd.read_parquet(Q1/'hfq.parquet',columns=h.KEY+h.BARS,filters=filters)
    raw = pd.read_parquet(Q1/'raw.parquet',columns=h.KEY+['volume','amount'],filters=filters)
    q = hf.merge(raw,on=h.KEY,how='left',suffixes=('','_raw'),validate='one_to_one')
    for k in ['volume','amount']:
        q[k] = q[k+'_raw'].fillna(q[k])
    return {s:g[h.KEY+h.BARS].sort_values('date') for s,g in q.groupby('symbol')}


def daily(symbol,add):
    d = pd.read_parquet(RAW/f'{symbol}.parquet',columns=h.KEY+h.BARS,filters=[('date','<=',LAST)]).sort_values('date')
    e = add[symbol]
    assert d.date.is_unique and e.date.is_unique and d.symbol.eq(symbol).all() and e.symbol.eq(symbol).all()
    x,y = d.loc[d.date>=OVER].reset_index(drop=True),e.loc[e.date<=LAST].reset_index(drop=True)
    pd.testing.assert_frame_equal(x,y,check_dtype=False,rtol=1.e-12,atol=1.e-10)
    full = pd.concat([d,e[e.date>LAST]],ignore_index=True)
    assert full.date.is_monotonic_increasing and full.date.is_unique and full.date.max()<=END
    return full,len(x)


def preflight():
    files = inputs()
    for s in S:
        week.config(O,s)
    a,add = calendar(),supplement()
    assert all(bool(eligible(d)['rz'])==active for d,active in a.items())
    cases,overlap = 0,{}
    for i,s in enumerate(uni().index):
        u,n = daily(s,add)
        overlap[s] = n
        if i%100==0:
            full = h.one(u,WEEKS)
            for end in sorted(DAILY_CHECKS):
                cal = WEEKS[WEEKS<=end]
                check = h.one(u[u.date<=end].copy(),cal)
                pd.testing.assert_frame_equal(full.loc[:end],check,check_exact=True)
                cases += 1
    save(OUT/'ready.json',dict(inputs=len(files),coverage=len(overlap),overlap=sum(overlap.values()),prefix=cases,
                               counts=[len(a),int(a.sum())]))
    print('source audit:',cases,'prefixes',len(overlap),'stocks',flush=True)


def bars():
    names,add = uni().index,supplement()
    folder = OUT/'bars'
    folder.mkdir(exist_ok=True)
    keys = {}
    for start in range(0,len(names),20):
        p = folder/f's{start:03d}.parquet'
        def build():
            return pd.concat([h.one(daily(s,add)[0],WEEKS).assign(symbol=s).reset_index()[COLS]
                              for s in names[start:start+20]],ignore_index=True)
        q = cached(p,build)
        assert len(q)==len(WEEKS)*20 and q.symbol.unique().tolist()==names[start:start+20].tolist()
        keys[p.name] = sha(p)
        print('weekly history through',start+20,flush=True)
    save(OUT/'bars.json',keys)


def compressed(p,**kw):
    tmp = p.with_suffix('.partial')
    with tmp.open('wb') as output:
        np.savez_compressed(output,**kw)
    tmp.replace(p)


def norm(frame):
    m = h.market(frame.close.unstack('symbol'),frame.amount.unstack('symbol'))
    n = len(m)
    return h.normalize(frame[h.FEATURES].to_numpy().reshape(n,580,30),frame.observed.to_numpy(bool).reshape(n,580),
                       m[h.MARKET].to_numpy(),week.CUT)


def features():
    files = read(OUT/'bars.json')
    assert len(files)==29
    def verified(k):
        p = OUT/'bars'/k
        assert sha(p)==files[k]
        return pd.read_parquet(p)
    f = pd.concat([verified(k) for k in sorted(files)],ignore_index=True).set_index(h.KEY).sort_index()
    assert f.index.equals(pd.MultiIndex.from_product([WEEKS,uni().index]))
    x,m,a = norm(f)
    for n in (1010,1280,1397,1402):
        for short,full in zip(norm(f.loc[:WEEKS[n-1]]),(x,m,a),strict=True):
            np.testing.assert_array_equal(short,full[:n])
    ck = {}
    assert read(OLD/'features.json')['array']==sha(OLD/'encoded_input.npz')
    with np.load(OLD/'encoded_input.npz',allow_pickle=False) as old:
        for k,y in [('stock',x),('market',m),('available',a)]:
            r = old[k]
            assert len(r)==1397
            error = float(np.max(abs(y[:1397].astype(float)-r)))
            assert error<= (0. if k=='available' else 1.e-5)
            ck[k] = error
    target = OUT/'input.npz'
    compressed(target,stock=x,market=m,available=a)
    save(OUT/'features.json',dict(records=len(f),checks=ck,weekly_prefixes=4,observed=int(f.observed.sum()),sha=sha(target)))
    print('feature identity',ck,flush=True)


def tensor():
    src = OUT/'input.npz'
    assert sha(src)==read(OUT/'features.json')['sha']
    with np.load(src,allow_pickle=False) as a:
        return a['stock'],a['market'],a['available']


def encode(s):
    net = week.encoder(O,LIB,s,uni().industry_id.values)
    x,m,a = tensor()
    ix = WEEKS.get_indexer(calendar().index)
    path = OUT/str(s)
    path.mkdir(exist_ok=True)
    hashes = {}
    for start in range(0,len(ix),12):
        p = path/f'b{start:03d}.npz'
        stamp = p.with_suffix('.sha256')
        subset = ix[start:start+12]
        if not stamp.exists():
            rows = [week.forward(net,x[i-39:i+1],m[i],a[i]) for i in subset]
            compressed(p,i=subset,z=np.stack([z for z,_ in rows]),score=np.stack([v for _,v in rows]))
            save(stamp,sha(p))
        assert sha(p)==read(stamp)
        hashes[p.name] = sha(p)
        with np.load(p,allow_pickle=False) as data:
            np.testing.assert_array_equal(data['i'],subset)
            assert data['z'].shape==(len(subset),580,128) and data['score'].shape==(len(subset),580)
            if start==0 or start+len(subset)==len(ix):
                i = subset[0]
                z,v = week.forward(net,x[i-39:i+1],m[i],a[i])
                np.testing.assert_array_equal(data['z'][0],z)
                np.testing.assert_array_equal(data['score'][0],v)
        print('singleton encoder',s,start+len(subset),flush=True)
    save(OUT/f's{s}.json',hashes)


def rosters():
    rows = {}
    for phase in fac.PHASES:
        (base,alternative),active = fac.rosters(phase)
        for day,ok in active.items():
            if not ok:
                rows[day] = None
                continue
            sub = base[base.date==day]
            b = sub[sub.side==1].set_index('symbol')['tail'].to_dict()
            p = sub.loc[sub.side==-1,'symbol'].tolist()
            t = alternative.loc[(alternative.date==day)&(alternative.side==-1),'symbol'].tolist()
            rows[day] = dict(b0=b,p6=p,t2=t)
    b,p,t = [pd.read_parquet(BOOK/f'{k}.parquet',columns=h.KEY+(['tail'] if k=='b0' else []),
                             filters=[('date','>',HIST),('date','<=',END)]) for k in ('b0','p6','t2')]
    for day in EXTRA:
        long = b[b.date==day].set_index('symbol')['tail'].to_dict()
        short,alt = (q.loc[q.date==day,'symbol'].tolist() for q in (p,t))
        rows[day] = dict(b0=long,p6=short,t2=alt)
    assert pd.DatetimeIndex(rows.keys()).equals(calendar().index)
    return rows


def panels(cal,first,last,use_extension):
    lo,hi = cal.searchsorted([first,last],side='right')
    assert lo>=282
    times = cal[lo-282:hi]
    def load(path):
        a = pd.read_parquet(path,columns=h.KEY+h.BARS,filters=[('date','>=',times[0]),('date','<=',times[-1])])
        prices = a[['open','high','low','close']]
        valid = ((prices>0.).all(1)&np.isfinite(prices).all(1)&
                 (a.low<=np.minimum(a.open,a.close))&(a.high>=np.maximum(a.open,a.close))&
                 np.isfinite(a.amount)&np.isfinite(a.volume)&(a.amount>=0.)&(a.volume>0.))
        return a[valid].set_index(h.KEY,verify_integrity=True)['close']
    r,v = (Q1/'raw.parquet',Q1/'hfq.parquet') if use_extension else (marks.RAW,marks.HFQ)
    raw,adjusted = load(r),load(v)
    return adjusted.loc[adjusted.index.isin(raw.index)].unstack('symbol').reindex(times)


def market():
    raw = read(Q1/'399317.json')['data']
    z = pd.DataFrame(raw['data'],columns=raw['item'])
    index = pd.Series(pd.to_numeric(z.close).to_numpy(),index=pd.to_datetime(z.timestamp)).sort_index()
    assert index.index.is_unique and index.index.max()==END
    return index


def encoded():
    active = calendar()
    ix = WEEKS.get_indexer(active.index)
    data = {s:read(OUT/f's{s}.json') for s in S}
    assert list(data[42])==list(data[43])==list(data[44])
    pos = 0
    for key in data[42]:
        block = {}
        for s in S:
            p = OUT/str(s)/key
            assert sha(p)==data[s][key]
            with np.load(p,allow_pickle=False) as f:
                ids = f['i']
                np.testing.assert_array_equal(ids,ix[pos:pos+len(ids)])
                block[s] = f['z'],f['score']
        for j,i in enumerate(ids):
            yield int(i),{s:(z[j],score[j]) for s,(z,score) in block.items()}
        pos += len(ids)
    assert pos==len(active)


def snapshot(u,t,day,i,x,m,a,index,c):
    label = day.date().isoformat()
    assert len(c)==282 and c.index[-1]<=day and day==WEEKS[i]
    row = dict(date=label,through=label,start=str(WEEKS[i-39].date()),session=str(c.index[-1].date()),
               symbols=u.index.tolist(),industries=u.industry_id.astype(int).tolist(),baskets=t,**eligible(day))
    return row,x[i-39:i+1],m[i],a[i],index.loc[:day],c


def export(path,obs):
    row,x,m,a,index,c = obs
    data = np.frombuffer(json.dumps(row,allow_nan=False).encode(),dtype=np.uint8)
    compressed(path,meta=data,stock=x,market=m,available=a,index_dates=index.index.to_numpy(),index_price=index.to_numpy(),
               sessions=c.index.to_numpy(),columns=c.columns.to_numpy(str),close=c.to_numpy(float))


def seal():
    cal = pd.DatetimeIndex(pd.read_parquet(marks.CAL,columns=['trade_date']).trade_date)
    assert cal.is_unique and cal.is_monotonic_increasing
    r,u,index = rosters(),uni(),market()
    old = panels(cal,min(r),HIST,False)
    new = panels(cal,EXTRA[0],END,True)
    weights = slim.weights(KIT/'weights')
    x,m,a = tensor()
    logs,published,proof = {},{},[]
    sessions,private = OUT/'sessions',OUT/'sealed'
    sessions.mkdir(exist_ok=True)
    private.mkdir(exist_ok=True)
    for j,(i,outputs) in enumerate(encoded()):
        day = WEEKS[i]
        label = str(day.date())
        tab = old if day<=HIST else new
        c = tab.loc[:day].iloc[-282:]
        row = snapshot(u,r[day],day,i,x,m,a,index,c)
        if label in DAILY_CHECKS:
            alt = panels(cal,day,day,day>HIST).reindex(columns=c.columns)
            pd.testing.assert_frame_equal(c,alt,check_exact=True)
            short = snapshot(u,r[day],day,i,x[:i+1],m[:i+1],a[:i+1],index.loc[:day],alt)
            assert week.case(row,outputs)==week.case(short,outputs)
            proof.append(label)
        if label<=week.FINAL:
            p = sessions/(label+'.npz')
            stamp = p.with_suffix('.sha256')
            if not stamp.exists():
                export(p,row)
                save(stamp,sha(p))
            assert sha(p)==read(stamp)
            published[label] = sha(p)
            from_disk = week.load(p)
            for full,saved in zip(row[1:4],from_disk[1:4],strict=True):
                np.testing.assert_array_equal(full,saved)
            assert row[0]==from_disk[0]
            pd.testing.assert_series_equal(row[4],from_disk[4],check_names=False,check_exact=True)
            pd.testing.assert_frame_equal(row[5],from_disk[5],check_names=False,check_exact=True)
            row = from_disk
        item = week.case(row,outputs)
        result = jack.step(item,weights)
        assert result['date']==label and result['active']==(r[day] is not None)
        # Checks may only consume these outputs after this whole phase has finished.
        path = private/(label+'.json')
        save(path,dict(request=item,answer=result))
        logs[label] = sha(path)
        if j%20==0:
            print('sealed snapshots',j+1,flush=True)
    assert len(logs)==457 and len(published)==455 and max(published)==week.FINAL
    assert set(proof)==set(logs)&DAILY_CHECKS
    save(OUT/'sessions.json',published)
    save(OUT/'locked.json',dict(private=logs,prefixes=proof,sessions=sha(OUT/'sessions.json')))
    print('all dates sealed',len(logs),len(proof),flush=True)


def references():
    for phase in fac.PHASES:
        p = KIT/f'{phase}.npz'
        with np.load(p,allow_pickle=False) as a:
            rows = json.loads(a['observations'].tobytes())
            arrays = {s:a[f'x{s}'] for s in S}
        j = 0
        for row in rows:
            m = row['market']
            if m['active']:
                row['features'].update({f'x{s}':arrays[s][j].tolist() for s in S})
                j += 1
            yield compact(row)
        assert all(j==len(v) for v in arrays.values())
    for row in read(audit.run('dual_lock')/'sealed/extension.json'):
        yield compact(row)


def compact(row):
    m = row['market']
    fields = ['active','date']+(['b0','p6','t2','trend'] if m['active'] else [])
    return dict(version='plain/1',market={k:m[k] for k in fields},features=row['features'],shock=row['shock'])


def existing():
    frames = []
    for name,tag,arms in [('plain_guard','plain_lock',slim.RULES),('fragile_root','jack_lock',['JACK'])]:
        for p in (audit.run(name)/'validation_intents.parquet',audit.run(tag)/'sealed/targets.parquet'):
            g = pd.read_parquet(p,columns=['date','arm','symbol','side','target'])
            frames.append(g[g.arm.isin(arms)&g.target.gt(0.)])
    a = pd.concat(frames)
    assert not a.duplicated(['date','arm','symbol','side']).any()
    return {(str(day.date()),k):dict(zip(zip(f.symbol,f.side),f.target,strict=True))
            for (day,k),f in a.groupby(['date','arm'])}


def check(x,y):
    a,b = np.asarray(x),np.asarray(y)
    assert a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all()
    return float(abs(a-b).max(initial=0.)),int((~np.isclose(a,b,rtol=1.e-4,atol=2.e-5)).sum())


def inputs_diff(item,ref,new,old):
    m,n = item['market'],ref['market']
    assert m['date']==n['date'] and m['active']==n['active']
    day = m['date']
    row = dict(date=day,active=m['active'],sorted_same=True,side_sets=True,rank_delta=0,baskets=True,
               sequence=True,trend=0.,shock=0.,representation=0.,rep_errors=0,shared=0,
               heads=0.,head_errors=0,score=0.,same_sign=True,same_flips=True,same_names=True,
               flip_delta=0,omit=0.,omit_errors=0)
    if not m['active']:
        return row
    row['baskets'] = (m['b0'].keys()==n['b0'].keys() and all(abs(v-n['b0'][k])<=EPS for k,v in m['b0'].items())
                      and all(set(m[k])==set(n[k]) for k in ('p6','t2')))
    row['trend'] = abs(m['trend']-n['trend'])
    a,b = item['shock'],ref['shock']
    row['sequence'] = all(a[k]==b[k] for k in ('date','through','sessions'))
    row['shock'] = max(check(a[k],b[k])[0] for k in ('long','short'))
    a,b = item['features'],ref['features']
    x,y = a['symbols'],b['symbols']
    row['sorted_same'] = x==y
    row['rank_delta'] = sum(i!=j for i,j in zip(x,y,strict=True))
    row['side_sets'] = set(x[:40])==set(y[:40]) and set(x[40:])==set(y[40:])
    shared = [i for i in x if i in y]
    row['shared'] = len(shared)
    values = [(a[f'x{s}'][x.index(i)],b[f'x{s}'][y.index(i)]) for s in S for i in shared]
    row['representation'],row['rep_errors'] = check(*zip(*values)) if values else (0.,1)
    d,e = new['decision'],old['decision']
    row['heads'],row['head_errors'] = check(*[[r['score'] for r in a['heads']] for a in (d,e)])
    row['score'],err = check(d['score'],e['score'])
    row['head_errors'] += err
    row['same_sign'] = d['main_long']==e['main_long']
    row['flip_delta'] = abs(d['flips']-e['flips'])
    row['same_flips'] = d['flips']==e['flips']
    x,y = [{r['symbol']:r for r in a['omit']} for a in (d,e)]
    row['same_names'] = {k for k,r in x.items() if r['flip']}=={k for k,r in y.items() if r['flip']}
    if shared:
        row['omit'],row['omit_errors'] = check(*[[a[k]['score_without'] for k in shared] for a in (x,y)])
    return row


def targeted(arm,date,new,ref,actual):
    m = {(r['symbol'],r['side']):r['weight'] for r in new['targets'][arm] if r['weight']>0.}
    assert all(w>0 for w in m.values()) and abs(sum(m.values())-float(new['active']))<=EPS
    keys = set(m)|set(actual)
    error = max((abs(m.get(k,0.)-actual.get(k,0.)) for k in keys),default=0.)
    protection = [a['facts']['protect'][arm] if a['active'] else 0. for a in (new,ref)]
    return dict(date=date,arm=arm,active=new['active'],unmatched=len(m.keys()^actual.keys()),support=len(keys),
                weight_error=error,hedge_error=abs(protection[0]-protection[1]),
                identical=(error<=EPS and m.keys()==actual.keys() and abs(protection[0]-protection[1])<=EPS))


def compare():
    lock = read(OUT/'locked.json')
    assert lock['sessions']==sha(OUT/'sessions.json')
    original = existing()
    models = slim.weights(KIT/'weights')
    rows,by_arm = [],[]
    for (label,sig),ref in zip(lock['private'].items(),references(),strict=True):
        p = OUT/'sealed'/(label+'.json')
        assert sha(p)==sig
        sealed = read(p)
        obs,new = sealed['request'],sealed['answer']
        assert label==ref['market']['date']==obs['market']['date']
        assert jack.step(obs,models)==new
        old = jack.step(ref,models)
        rows.append(inputs_diff(obs,ref,new,old))
        for k in week.ARMS:
            known = original.pop((label,k),{})
            assert bool(known)==new['active']
            by_arm.append(targeted(k,label,new,old,known))
    assert len(rows)==457 and len(by_arm)==2285 and not original
    save(OUT/'identity.parquet',pd.DataFrame(rows))
    save(OUT/'positions.parquet',pd.DataFrame(by_arm))
    print('checked',len(rows),'dates across',len(by_arm),'decisions',flush=True)


def report():
    q = pd.read_parquet(OUT/'identity.parquet')
    f = pd.read_parquet(OUT/'positions.parquet')
    assert q.active.sum()==444 and q.date.is_unique and f.date.nunique()==457 and f.arm.nunique()==5
    flags = ['sorted_same','side_sets','baskets','sequence','same_sign','same_flips','same_names']
    fails = {k:int((~q[k]).sum()) for k in flags}
    fails.update({k:int(q[k].sum()) for k in ('rep_errors','head_errors','omit_errors')})
    fails.update({k:int((q[k]>EPS).sum()) for k in ('trend','shock')})
    peaks = {k:float(q[k].max()) for k in ('trend','shock','representation','heads','score','omit','flip_delta','rank_delta')}
    arms = {k:dict(dates=len(r),failed=int((~r.identical).sum()),rows=int(r.support.sum()),
                   distinct=int(r.unmatched.sum()),max_weight=float(r.weight_error.max()),max_protect=float(r.hedge_error.max()))
            for k,r in f.groupby('arm')}
    signals = bool(q.same_sign.all())
    trades = bool(f.identical.all())
    inputs_ok = not any(fails[k] for k in ('sorted_same','side_sets','baskets','sequence','rep_errors','trend','shock'))
    files = {str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and 'source' not in p.relative_to(OUT).parts
             and p.suffix in ('.npz','.parquet','.json') and p.stem not in ('jobs','summary','manifest')}
    save(OUT/'summary.json',dict(active=int(q.active.sum()),days=len(q),sessions=len(read(OUT/'sessions.json')),
         forward_calls=len(q)*len(S),inputs=inputs_ok,signals=signals,trades=trades,
         complete=(not any(fails.values()) and trades),failures=fails,max_abs=peaks,arms=arms,
         prices=read(OUT/'ready.json'),features=read(OUT/'features.json'),prefix=read(OUT/'locked.json')['prefixes'],
         files=files))
    print('agreement',inputs_ok,signals,trades,'failures',fails,flush=True)


if __name__=='__main__':
    stage = sys.argv[1]
    if stage=='publish':
        jobs = dict(preflight=['ready.json'],bars=['bars.json'],features=['input.npz','features.json'])
        jobs.update({f'encode_{s}':[f's{s}.json'] for s in S})
        jobs.update(seal=['sessions.json','locked.json'],compare=['identity.parquet','positions.parquet'],report=['summary.json'])
        prereq = [read(audit.run(k)/'jobs.json')[-1]['id'] for k in PARENTS]
        sources = audit.fixed.deps()+[Path(k.__file__) for k in (audit,h,week,slim,jack)]+[ROOT/'scripts/root_session.py']
        publish(Path(__file__),sys.argv[2],inputs,jobs,prereq,deps=sources,protocol=PROTOCOL)
    elif stage.startswith('encode_'):
        encode(int(stage.split('_')[1]))
    else:
        dict(preflight=preflight,bars=bars,features=features,seal=seal,compare=compare,report=report)[stage]()

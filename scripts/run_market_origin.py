"""End-to-end, CPU-only audit of every trade input, all seven choices, and five supply limits."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

import root_market as app
import run_t2_origin as second
from hybrid_persistent import ROOT, O, OUT, publish, read, save, sha

first,engine = second.first,app.engine
audit,week,policy,pair = first.audit,app.week,app.policy,app.pair
mods = (app,engine,app.tail,week,policy,week.h,week.slim,week.jack,pair,pair.root_six,app.flow)
parents = ('day_root','rank_origin','t2_origin','b0_origin','root_kit','pair_kit','flow_supply')
PROTOCOL = ROOT/'docs/research_20261214_market_origin_protocol.md'
PRIOR = O/'december_book_v1/a002/old/builder/src'
TAIL = O/'pure_long_net_training_v1/a001'
MONEY = (ROOT/'data/akshare_580_daily/daily_raw/daily.parquet',audit.run('q1_december')/'raw.parquet')
RATES = ('0','25','50','75','100')
PERIODS = ('validation','continuous')
KEY = ['date','arm','scenario','side','symbol']
STRICT = (app.FIRST,app.RESET,'2024-02-02',app.STOP)


def dates():
    days = read(first.DAY/'sessions.json')
    assert len(days)==455 and list(days)==sorted(days)
    assert list(days)[0]==app.START and list(days)[153]==app.RESET and list(days)[-1]==app.STOP
    return days


def relative(p):
    return p.relative_to(ROOT).as_posix()


def configuration():
    kit = audit.run('root_kit')/'weights'
    cal = audit.run('b0_origin')/'calendar.npz'
    libs = dict(rank=first.LIB,other=second.LIB,proxy=PRIOR)
    registry = first.ids()
    assets = dict(core=[cal,*(TAIL/f'TAIL_{s}.pt' for s in (42,43)),*(kit/f's{s}.json' for s in week.S)])
    for label,p in libs.items():
        assets[label] = sorted((p/'quant_mvp').rglob('*.py'))
    assets['proxy'] += [week.params(O,s)/n for s in week.S for n in ('config.yaml','best.pt')]
    with np.load(first.DAY/'sessions'/(app.START+'.npz'),allow_pickle=False) as z:
        metadata = json.loads(z['meta'].tobytes())
    config = dict(libraries={k:relative(p) for k,p in libs.items()},tail=relative(TAIL),root=relative(kit),
                  calendar=relative(cal),names=metadata['symbols'],industries=metadata['industries'],
                  modules=[Path(m.__file__).name for m in mods])
    assert config['names']==first.prep(registry['B0',42])['symbols']
    for label in ('B0','P6','T2'):
        assets[label],config[label] = [],{}
        for s in policy.SEEDS:
            v = registry[label,s] if label!='T2' else second.ids()['P6',s]
            p = v['run']
            assets[label] += [p/'config.yaml',p/'preprocessing.json',*(p/f'epoch_{e}.pt' for e in v['epochs'])]
            record = dict(epochs=v['epochs'],run=relative(p))
            if label!='B0':
                record['head'] = relative(v['head'])
                assets[label].append(v['head'])
            config[label][str(s)] = record
    config['assets'] = {k:{relative(p):sha(p) for p in paths} for k,paths in assets.items()}
    return config


def inputs():
    paths = [ROOT/'tests/test_market_origin.py',ROOT/'docs/research_20261214_market_origin_precision.md']
    for tag in parents:
        paths.extend(audit.signed(tag))
        paths.append(ROOT/f'docs/research_20261214_{tag}_results.md')
    for tag in ('pair_kit','flow_supply'):
        paths += audit.signed(tag,[f'{p}_{k}.parquet' for p in PERIODS for k in ('panel','positions')])
    paths += audit.signed('rank_origin',['source_panels.npz','calendar.parquet'])
    paths += audit.signed('day_root',['sessions.json',*(f's{s}.json' for s in week.S)])
    paths += audit.signed('b0_origin',['calendar.npz',*(p+'_long.parquet' for p in PERIODS)])
    paths += audit.book.locked(audit.run('flow_supply')/'manifest.json',*MONEY)
    paths += audit.book.locked(audit.run('rank_origin')/'manifest.json',first.REG,first.SPEC)
    paths += [second.WEIGHTS/f's{s}'/'lock.json' for s in policy.SEEDS]
    for k in ('B0','P6','T2'):
        tag = 'rank_origin' if k!='T2' else 't2_origin'
        paths += audit.signed(tag,[f'scores_{k}_{s}.npz' for s in policy.SEEDS])
    day = first.DAY
    proof = read(day/'summary.json')['files']
    for p in [day/'sessions'/(k+'.npz') for k in dates()]+[day/str(s)/k for s in week.S for k in read(day/f's{s}.json')]:
        assert sha(p)==proof[str(p.relative_to(day))]
        paths.append(p)
    upstream = {}
    for tag in parents:
        p = audit.run(tag)
        upstream.update(read(p/'manifest.json')['files'])
        upstream.update({str(p/k):v for k,v in read(p/'summary.json')['files'].items()})
    config = configuration()
    for items in config['assets'].values():
        for k,h in items.items():
            p = ROOT/k
            assert upstream.get(str(p))==h,k
            paths.append(p)
    for mod,tag in [(first,'rank_origin'),(policy,'rank_origin'),(second,'t2_origin'),(week,'day_root'),
                    (app.tail,'b0_origin'),(app.flow,'flow_supply'),(pair,'pair_kit'),
                    (pair.root_six,'pair_kit'),(week.jack,'day_root'),(week.slim,'day_root'),(week.h,'day_root')]:
        p = Path(mod.__file__)
        prior = audit.run(tag)/'source'/p.name
        assert sha(p)==sha(prior)==upstream[str(prior)]
        paths.append(prior)
    return list(dict.fromkeys(paths))


def source(keys):
    p = audit.run('rank_origin')/'source_panels.npz'
    with np.load(p,allow_pickle=False) as a:
        return {k:a[k] for k in keys}


def preflight():
    src = inputs()
    stamp = read(audit.run('rank_origin')/'summary.json')
    assert stamp['market']['eligibility']==stamp['market']['snapshot']==0
    assert read(audit.run('b0_origin')/'summary.json')['accepted']
    cfg = configuration()
    models = engine.Banks(ROOT,cfg)
    assert len(models.models)==3 and len(models.encoders)==3
    observed = source(['dates','names','row'])
    assert observed['names'].tolist()==cfg['names']
    days = pd.DatetimeIndex(list(dates()))
    assert pd.DatetimeIndex(observed['dates']).equals(days[13:])
    np.testing.assert_array_equal(first.GRID.get_indexer(days[13:]),observed['row'])
    assert first.GRID.get_indexer(days).min()>=week.CUT
    save(OUT/'config.json',cfg)
    save(OUT/'ready.json',dict(files=len(src),config=sha(OUT/'config.json'),periods=PERIODS,strict=STRICT,
                      forecast_models=45,proxy=3,warm=13))
    print('loaded all models',len(src),flush=True)


def config():
    p = OUT/'config.json'
    assert sha(p)==read(OUT/'ready.json')['config']
    return read(p)


def warmup():
    cfg = config()
    models = engine.Banks(ROOT,cfg,second=False)
    data = source(['stock','market','available'])
    ix = first.GRID.get_indexer(pd.DatetimeIndex(list(dates())[:13]))
    pieces = OUT/'warm'
    pieces.mkdir(exist_ok=True)
    chunks = []
    for n,t in enumerate(ix):
        p = pieces/f'{n}.npz'
        z = None
        if not p.with_suffix('.json').is_file():
            z = models.scores(data['stock'][t-39:t+1],data['market'][t],data['available'][t],'B0')
        raw = first.block(p,z)
        assert raw.shape==(5,3,580) and np.all(np.isfinite(raw)==data['available'][t])
        if n in (0,12):
            repeat = models.scores(data['stock'][t-39:t+1],data['market'][t],data['available'][t],'B0')
            np.testing.assert_array_equal(raw,repeat)
        chunks.append(raw)
        print('warm B0',n+1,flush=True)
    first.zipped(OUT/'warm.npz',i=ix,B0=np.stack(chunks))
    save(OUT/'warm.json',dict(sha=sha(OUT/'warm.npz'),dates=list(dates())[:13]))


def batches():
    tables = [read(first.DAY/f's{s}.json') for s in week.S]
    assert list(tables[0])==list(tables[1])==list(tables[2])
    count = 0
    for key in tables[0]:
        data = []
        for s,proof in zip(week.S,tables,strict=True):
            p = first.DAY/str(s)/key
            assert sha(p)==proof[key]
            with np.load(p,allow_pickle=False) as f:
                take = f['i']<len(first.GRID)
                data.append((f['i'][take],f['z'][take],f['score'][take]))
        for j,n in enumerate(data[0][0]):
            assert all(q[0][j]==n for q in data)
            count += 1
            yield n,dict(z=np.stack([q[1][j] for q in data]),score=np.stack([q[2][j] for q in data]))
    assert count==455


def base_scores(cfg):
    out = {}
    for k in ('B0','P6','T2'):
        path = audit.run('t2_origin' if k=='T2' else 'rank_origin')
        cols = []
        for s in policy.SEEDS:
            with np.load(path/f'scores_{k}_{s}.npz',allow_pickle=False) as v:
                assert v['epochs'].tolist()==cfg[k][str(s)]['epochs']
                cols.append(v['score'])
        out[k] = np.stack(cols).transpose(2,0,1,3)
        assert out[k].shape==(442,5,3,580)
    return out


def liquidity(new,names):
    begin,end = ('2026-09-01',app.STOP) if new else ('2017-10-01','2026-10-09')
    v = pd.read_parquet(MONEY[int(new)],columns=['date','symbol','amount'],
             filters=[('date','>=',pd.Timestamp(begin)),('date','<=',pd.Timestamp(end))])
    z = v.pivot(index='date',columns='symbol',values='amount').sort_index()
    assert z.columns.tolist()==names and z.index.max()<=pd.Timestamp(end)
    return z


def checkpoint(path,content):
    # Only raw observations and stock-level forwards are allowed in decision caches.
    p = path.with_suffix('.json')
    if not p.exists():
        first.zipped(path,**content)
        save(p,sha(path))
    assert sha(path)==read(p)
    current = app.fields(path,content)
    for k,a in content.items():
        np.testing.assert_array_equal(current[k],a)
    return read(p)


def export():
    cfg = config()
    for key in ('observations','original'):
        (OUT/key).mkdir(exist_ok=True)
    assert sha(OUT/'warm.npz')==read(OUT/'warm.json')['sha']
    warm = app.fields(OUT/'warm.npz',('B0','i'))
    raw = source(['row','stock','market','available','amount','eligible','features'])
    scored = base_scores(cfg)
    turnover = [liquidity(new,cfg['names']) for new in (False,True)]
    weeks = {}
    for i,((day,stamp),(n,pred)) in enumerate(zip(dates().items(),batches(),strict=True)):
        assert first.GRID[n]==pd.Timestamp(day)
        p = first.DAY/'sessions'/f'{day}.npz'
        meta,x,m,a,index,panel = week.load(engine.checked(p,stamp))
        assert meta['symbols']==panel.columns.tolist()==cfg['names'] and meta['industries']==cfg['industries']
        row = {k:meta[k] for k in ('date','through','start','session','quarter','rz','latest')}
        np.testing.assert_array_equal(x,raw['stock'][n-39:n+1])
        np.testing.assert_array_equal(m,raw['market'][n])
        ob = dict(meta=np.frombuffer(json.dumps(row,allow_nan=False).encode(),dtype=np.uint8),
            stock=x,market=m,mask=raw['available'][n],proxy_mask=a,
            index_dates=index.index.to_numpy(),index_price=index.to_numpy(),
            sessions=panel.index.to_numpy(),close=panel.to_numpy(float))
        if i<13:
            assert warm['i'][i]==n
            pred.update(B0=warm['B0'][i])
        else:
            j = i-13
            assert raw['row'][j]==n
            obs = turnover[int(first.GRID[n]>first.HISTORY)]
            ob.update(amount=raw['amount'][j],features=raw['features'][j],eligible=raw['eligible'][j],
                      turnover=obs.loc[panel.index[-20:]].to_numpy(float))
            pred.update({k:v[j] for k,v in scored.items()})
        assert set(pred)==set(app.score_fields(i>=13,scored))
        app.decode(ob,day)
        weeks[day] = dict(raw=checkpoint(OUT/'observations'/p.name,ob),score=checkpoint(OUT/'original'/p.name,pred))
        if i%25==0:
            print('observations',day,i+1,flush=True)
    assert len(weeks)==455
    save(OUT/'observations.json',dict(**cfg,weeks=weeks))
    save(OUT/'source_lock.json',dict(observations=sha(OUT/'observations.json'),warm=sha(OUT/'warm.npz')))


def prepared():
    q = read(OUT/'source_lock.json')
    p = OUT/'observations.json'
    assert q['observations']==sha(p)
    info = read(p)
    assert list(info['weeks'])==list(dates()) and {k:v for k,v in info.items() if k!='weeks'}==config()
    return info


def strict_test():
    info = prepared()
    models = engine.Banks(ROOT,info)
    records = []
    for day in STRICT:
        item,v = app.inputs(OUT,info,day,models)
        _,fresh = app.inputs(OUT,info,day,models,True)
        assert v.keys()==fresh.keys()
        history = app.calendar(ROOT/info['calendar'],day)
        prev = app.past(OUT,info,day,history,models)
        plain = app.build(day,item,v,history,prev,models)[0]
        direct = app.build(day,item,fresh,history,prev,models)[0]
        for k in v:
            x,y = v[k],fresh[k]
            both = np.isfinite(x)&np.isfinite(y)
            peak = float(np.max(np.abs(x[both]-y[both])))
            delta = int((np.isfinite(x)!=np.isfinite(y)).sum())
            records.append(dict(date=day,field=k,values=int(both.sum()),max_error=peak,missing=delta,
                                exact=bool(np.array_equal(x,y,equal_nan=True))))
        for k in app.RULES:
            a,b = [app.decide(data,models,k,.625,top=50) for data in (plain,direct)]
            assert a==b and json.dumps(a,allow_nan=False)
            limits = {s:(i+1.)/(len(a['capacity'])+1) for i,s in enumerate(a['capacity'])}
            ans = app.decide(direct,models,k,limits)
            assert ans['gross']<=1.+1.e-12 and ans['net']*a['net']>=-1.e-12
            print('checked model path',day,k,len(ans['targets']),flush=True)
    save(OUT/'strict.parquet',pd.DataFrame(records))


def offer(plans,models):
    q = plans['case']
    p = plans['prices']
    a,s,_ = pair.explain(q,p,False,models.weights)
    b,t,_ = pair.explain(app.observation(plans,pair.LITE),p,True,models.weights)
    f,u = app.flow.explain(app.observation(plans,app.flow.ARM),p,plans['amounts'],models.weights)
    assert a['decision']==b['decision']==f['decision'] and a['active']==b['active']==f['active']
    for k in app.RULES:
        if k==app.flow.ARM:
            yield k,f['decision'],f['facts'],u,f['targets']
        elif k==pair.LITE:
            yield k,b['decision'],b['facts'],t,b['targets'][k]
        else:
            yield k,a['decision'],a['facts'],s,a['targets'][k]


def seal():
    info = prepared()
    models = engine.Banks(ROOT,info,strict=False)
    series = app.calendar(ROOT/info['calendar'],app.STOP)
    prev = {}
    selected,changes,targets,signals = [],[],[],[]
    for i,day in enumerate(info['weeks']):
        if day==app.RESET:
            prev = {}
        item,raw = app.inputs(OUT,info,day,models)
        data,prev = app.build(day,item,raw,series,prev,models)
        if day in (*STRICT,app.START,'2020-12-25'):
            truncated = app.calendar(ROOT/info['calendar'],day)
            state = app.past(OUT,info,day,truncated,models)
            partial,check = app.build(day,item,raw,truncated,state,models)
            assert prev==check and partial['ranks']==data['ranks'] and partial['case']==data['case']
        date = pd.Timestamp(day)
        for name,ranking in data['ranks'].items():
            for rank,v in enumerate(ranking,1):
                selected.append(dict(date=date,role=name,rank=rank,**v))
        for arm,decision,facts,sell,orders in offer(data,models):
            active = decision is not None
            assert active==(i>=13)
            h = facts['protect'][arm] if active else None
            for rate in RATES:
                q = pair.limit(orders,sell,dict.fromkeys(sell,int(rate)/100.))
                for r in q['targets']:
                    targets.append((date,arm,rate,r['side'],r['symbol'],r['weight']))
                changes.append(dict(date=date,arm=arm,scenario=rate,**{k:v for k,v in q.items() if k!='targets'}))
            signals.append(dict(date=date,arm=arm,active=active,main_long=decision['main_long'] if active else None,
                      score=decision['score'] if active else None,flips=decision['flips'] if active else None,
                      protection=h,proxy='|'.join(data['case']['features']['symbols']) if active else ''))
        if i%25==0:
            print('sealed',i+1,day,flush=True)
    tables = dict(selected=pd.DataFrame(selected),changes=pd.DataFrame(changes),signals=pd.DataFrame(signals),
                  targets=pd.DataFrame(targets,columns=KEY+['target']))
    assert len(signals)==455*7 and len(changes)==455*7*5 and len(selected)==455*20+442*20
    assert not tables['targets'].duplicated(KEY).any()
    lock = {}
    for k,f in tables.items():
        p = OUT/(k+'.parquet')
        save(p,f)
        lock[p.name] = sha(p)
    for p in ('strict.parquet','observations.json','source_lock.json'):
        lock[p] = sha(OUT/p)
    save(OUT/'sealed.json',lock)


def phase(day):
    return 'validation' if day<app.RESET else ('history' if day<='2026-10-09' else 'extension')


def align(a,b,keys,column):
    assert a[column].gt(0.).all() and b[column].gt(0.).all()
    x = a[keys+[column]].merge(b[keys+[column]],on=keys,how='outer',validate='one_to_one',indicator=True,
                              suffixes=('_new','_ref'))
    x['abs_error'] = np.abs(x[column+'_new'].fillna(0.)-x[column+'_ref'].fillna(0.))
    x['unmatched'] = x['_merge']!='both'
    return x


def report():
    assert all(sha(OUT/k)==h for k,h in read(OUT/'sealed.json').items())
    info = prepared()
    for day,q in info['weeks'].items():
        for folder,key in [('observations','raw'),('original','score')]:
            assert sha(OUT/folder/f'{day}.npz')==q[key]
    exact = pd.read_parquet(OUT/'strict.parquet')
    signals = pd.read_parquet(OUT/'signals.parquet')
    positions = pd.read_parquet(OUT/'targets.parquet')
    selected = pd.read_parquet(OUT/'selected.parquet')
    day = signals[signals.arm=='SPLIT'].set_index('date',verify_integrity=True)
    assert pd.DatetimeIndex(list(info['weeks'])).equals(day.index)
    tests,ref,legs = {},[],[]
    for tag in ('pair_kit','flow_supply'):
        path = audit.run(tag)
        control = pd.concat([pd.read_parquet(path/f'{p}_panel.parquet') for p in PERIODS],ignore_index=True)
        control['date'] = pd.to_datetime(control.date)
        f = control.set_index('date',verify_integrity=True)
        assert day.index.equals(f.index)
        ok = day.active&f.active
        tests[tag] = dict(active=int((day.active!=f.active).sum()),
                     sign=int((day.loc[ok,'main_long']!=f.loc[ok,'main_long']).sum()),
                     score=float((day.score[ok]-f.score[ok]).abs().max()),
                     above=int((~np.isclose(day.score[ok],f.score[ok],rtol=1.e-4,atol=2.e-5)).sum()),
                     flips=int((day.flips[ok]!=f.flips[ok]).sum()))
        for p in PERIODS:
            ref.append(pd.read_parquet(path/f'{p}_positions.parquet',filters=[('scenario','in',list(RATES))]))
    for p in PERIODS:
        legs.append(pd.read_parquet(audit.run('b0_origin')/f'{p}_long.parquet',columns=['date','symbol','weight']))
    long = align(selected[selected.role=='b0'],pd.concat(legs,ignore_index=True),['date','symbol'],'weight')
    assert len(long.groupby('date'))==455
    x = align(positions,pd.concat(ref,ignore_index=True),KEY,'target')
    f = x.groupby(['date','arm','scenario']).agg(positions=('abs_error','size'),unmatched=('unmatched','sum'),
                       max_error=('abs_error','max'),l1=('abs_error','sum')).reset_index()
    base = pd.read_parquet(OUT/'changes.parquet')[['date','arm','scenario']]
    f = base.merge(f,on=['date','arm','scenario'],how='outer',validate='one_to_one')
    assert len(f)==455*7*5
    cols = ['positions','unmatched','max_error','l1']
    f[cols] = f[cols].fillna(0.)
    f['phase'] = f.date.dt.strftime('%Y-%m-%d').map(phase)
    f['different'] = f.max_error.gt(1.e-12)|f.unmatched.gt(0)
    result = f.groupby(['phase','arm','scenario']).agg(days=('date','size'),positions=('positions','sum'),
               unmatched=('unmatched','sum'),max_error=('max_error','max'),different=('different','sum'),
               max_l1=('l1','max')).reset_index()
    assert len(result)==7*5*3
    save(OUT/'compare.parquet',result)
    save(OUT/'audit.parquet',f)
    diff = x.loc[x.unmatched|x.abs_error.gt(1.e-12)]
    if len(diff):
        save(OUT/'differences.parquet',diff)
    ok = bool(not f.different.any() and all(not (v['active'] or v['sign'] or v['flips'] or v['above'])
                  for v in tests.values()) and not long.unmatched.any() and long.abs_error.max()<=1.e-12
                  and exact.exact.all())
    files = audit.fixed.stamp()
    files['warm.npz'] = sha(OUT/'warm.npz')
    row = dict(accepted=ok,dates=len(day),active=int(day.active.sum()),order_count=len(positions),
             unmatched=int(x.unmatched.sum()),errors=int(len(diff)),max_error=float(x.abs_error.max()),
             long_unmatched=int(long.unmatched.sum()),long_error=float(long.abs_error.max()),n_long=len(long),
             signals=tests,strict=dict(days=STRICT,exact=int(exact.exact.sum()),checks=len(exact),
                                max_error=float(exact.max_error.max()),missing=int(exact.missing.sum())),
             files=files)
    save(OUT/'summary.json',row)
    print('accepted',ok,'weights',len(positions),'unmatched',row['unmatched'],'errors',row['errors'],flush=True)


if __name__=='__main__':
    cmd = sys.argv[1]
    if cmd=='publish':
        jobs = dict(preflight=['config.json','ready.json'],warmup=['warm.npz','warm.json'],
                    export=['observations.json','source_lock.json'],strict_test=['strict.parquet'],
                    seal=['sealed.json','signals.parquet','changes.parquet','targets.parquet','selected.parquet'],
                    report=['audit.parquet','compare.parquet','summary.json'])
        requires = [read(audit.run(k)/'jobs.json')[-1]['id'] for k in parents]
        source = (audit,first,second,first.members,first.members.mix,*mods)
        publish(Path(__file__),sys.argv[2],inputs,jobs,requires,protocol=PROTOCOL,
                deps=audit.fixed.deps()+[Path(m.__file__) for m in source])
    else:
        dict(preflight=preflight,warmup=warmup,export=export,strict_test=strict_test,seal=seal,report=report)[cmd]()

"""Append December observations to the November Q1 snapshot in a new directory."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import importlib.metadata
from pathlib import Path
import sys
import time
import uuid
import zipfile

import numpy as np
import pandas as pd

from hybrid_persistent import O, OUT, ROOT, read, save, sha, publish, cached

BASE = O/'weekly_extension_v1/a001'
OLD = BASE/'snapshot'
BUNDLE = BASE/'source/q1_383992e210b828909f4a.zip'
UNIVERSE = ROOT/'data/sw_580_observed_features_2000_fri_path30/universe.csv'
CAL = ROOT/'data/ashare_v2/calendar/sina_trade_dates.parquet'
SRC = O/'market_bar_inputs_v1/sources'
FIELDS = ['open','high','low','close','volume','amount']
START, BOUND, LAST = map(pd.Timestamp,['2026-11-16','2026-11-30','2026-12-11'])
KEY = ['date','symbol']
RAW = OUT/'observations'
PROTOCOL = ROOT/'docs/research_20261213_q1_december_protocol.md'


def inputs():
    m = read(OLD/'manifest.json')
    assert sha(OLD/'manifest.json')==read(BASE/'complete.json')['snapshot']
    assert all(sha(Path(p))==h for p,h in m['sources'].items())
    assert all(sha(OLD/p)==h for p,h in m['files'].items())
    assert sha(BUNDLE)==read(BASE/'ready.json')['package']
    assert sha(SRC/'399317.json')==next(r for r in read(SRC/'sources.json')['files'] if r['code']=='399317')['sha256']
    return [OLD/'manifest.json',BASE/'complete.json',BASE/'ready.json',SRC/'sources.json',SRC/'399317.json',
            *map(Path,m['sources']),*[OLD/p for p in m['files']]]


def items():
    return [(s,k) for s in sorted(pd.read_csv(UNIVERSE).symbol) for k in ('raw','hfq')]


def preflight():
    import hashlib
    p = read(OLD/'manifest.json')
    assert p['n_weeks']==1404 and p['n_stocks']==580 and len(items())==1160
    assert p['sources'][str(UNIVERSE)]==sha(UNIVERSE) and p['sources'][str(CAL)]==sha(CAL)
    assert pd.Timestamp(pd.read_parquet(CAL).trade_date.max())>=LAST
    v = importlib.metadata.version('akshare')
    assert v==read(BASE/'ready.json')['akshare']=='1.18.94'
    with zipfile.ZipFile(Path(__file__).with_name(BUNDLE.name)) as b:
        assert b.testzip() is None
        assert hashlib.sha256(b.read('scripts/build_dataset_snapshot.py')).hexdigest()==p['builder_sha256']
    RAW.mkdir(exist_ok=True)
    for k in ['raw','hfq']:
        x = pd.read_parquet(BASE/(k+'.parquet'),columns=KEY+FIELDS,filters=[('date','>=',START)])
        assert x.date.max()==BOUND and x.symbol.nunique()==580
        q = x.iloc[:5].reset_index(drop=True)
        path = OUT/('smoke_'+k+'.parquet')
        pd.testing.assert_frame_equal(q,cached(path,lambda:q),check_exact=True)
        pd.testing.assert_frame_equal(q,cached(path,lambda:1/0),check_exact=True)
    save(OUT/'ready.json',dict(akshare=v,items=len(items()),package=sha(BUNDLE)))
    print('ready',v,len(items()),flush=True)


def limits():
    # The vendor library makes a few requests per observation. Bound individual stalls.
    import requests
    current = requests.Session.request
    def request(self,*args,**kw):
        kw['timeout'] = kw.get('timeout') or (8,25)
        return current(self,*args,**kw)
    requests.Session.request = request


def fetch(item):
    import akshare as ak
    symbol,kind = item
    path = RAW/f'{symbol}_{kind}.parquet'
    def load():
        code,exchange = symbol.split('.')
        vendor = {'SS':'sh','SZ':'sz'}[exchange]+code
        r = ak.stock_zh_a_daily(symbol=vendor,start_date='20261116',end_date='20261211',
                                adjust='hfq' if kind=='hfq' else '')
        if r is None or not len(r):
            raise ValueError('missing overlap')
        f = r[['date',*FIELDS]].copy()
        f['date'] = pd.to_datetime(f.date)
        f['symbol'] = symbol
        assert f.date.is_unique and f.date.between(START,LAST).all() and (f.date<=BOUND).any()
        return f.sort_values('date').reset_index(drop=True)
    for retry in range(4):
        try:
            x = cached(path,load)
            assert x.symbol.eq(symbol).all()
            return dict(symbol=symbol,kind=kind,rows=len(x),new=int(x.date.gt(BOUND).sum()),sha256=sha(path))
        except Exception as e:
            if retry==3:
                return dict(symbol=symbol,kind=kind,error=type(e).__name__+' '+str(e)[:140])
            time.sleep(2**retry)


def acquire():
    assert read(OUT/'ready.json')['akshare']==importlib.metadata.version('akshare')
    tables = []
    with ProcessPoolExecutor(max_workers=3,initializer=limits) as pool:
        todo = [pool.submit(fetch,t) for t in items()]
        for p in as_completed(todo):
            r = p.result()
            tables.append(r)
            if len(tables)%10==0 or 'error' in r or len(tables)<=3:
                print('tables',len(tables),'/1160, errors',sum('error' in x for x in tables),flush=True)
    tables.sort(key=lambda a:(a['symbol'],a['kind']))
    assert len(tables)==1160
    save(OUT/'acquisition.json',dict(provider='akshare.stock_zh_a_daily',version=read(OUT/'ready.json')['akshare'],
                                     tables=tables))
    errors = [r for r in tables if 'error' in r]
    assert not errors,(len(errors),errors[:3])
    save(OUT/'acquired.json',dict(tables=len(tables),sha256=sha(OUT/'acquisition.json')))

def index_frame(j):
    data = j['data']
    assert str(data['indexCode'])=='399317'
    df = pd.DataFrame(data['data'],columns=data['item'])
    df['date'] = pd.to_datetime(df.timestamp)
    out = df.set_index('date',verify_integrity=True).sort_index()[FIELDS].apply(pd.to_numeric)
    assert out.gt(0).all().all()
    return out


def get_index():
    import requests
    p = OUT/'399317.json'
    src = read(SRC/'sources.json')
    old = index_frame(read(SRC/'399317.json'))
    params = dict(indexCode='399317',startDate='2005-02-03',endDate='2026-12-11',frequency='day')
    for retry in range(3):
        try:
            if not p.exists():
                response = requests.get(src['url'],params=params,timeout=(8,25))
                response.raise_for_status()
                j = response.json()
                df = index_frame(j)
                assert df.index.max()==LAST and df.index.min()==old.index.min()
                tmp = p.with_suffix('.tmp')
                tmp.write_bytes(response.content)
                tmp.replace(p)
            df = index_frame(read(p))
            pd.testing.assert_frame_equal(old,df.loc[:old.index.max()],rtol=1e-12,atol=1e-10,check_dtype=False)
            save(OUT/'index.json',dict(available=True,params=params,rows=len(df),common=len(old),sha256=sha(p)))
            print('index overlap',len(old),'of',len(df),flush=True)
            return
        except Exception as e:
            if retry==2 or p.exists():
                save(OUT/'index.json',dict(available=False,params=params,error=type(e).__name__,hash=sha(p) if p.exists() else None))
                print('index unavailable',type(e).__name__,flush=True)
                return
            time.sleep(2**retry)


def merge():
    receipt = read(OUT/'acquisition.json')
    assert sha(OUT/'acquisition.json')==read(OUT/'acquired.json')['sha256']
    issues,joins = [],{}
    for kind in ['raw','hfq']:
        old = pd.read_parquet(BASE/(kind+'.parquet'),columns=KEY+FIELDS)
        assert old.date.max()==BOUND
        prior = {s:g.set_index('date')[FIELDS].sort_index() for s,g in old[old.date>=START].groupby('symbol')}
        extra = []
        for row in receipt['tables']:
            if row['kind']!=kind:
                continue
            symbol = row['symbol']
            p = RAW/f'{symbol}_{kind}.parquet'
            assert sha(p)==row['sha256']
            x = pd.read_parquet(p)
            a,b = prior[symbol],x[x.date<=BOUND].set_index('date')[FIELDS].sort_index()
            if not a.index.equals(b.index) or a.empty:
                issues.append(dict(symbol=symbol,kind=kind,field='dates',old=len(a),new=len(b)))
            common = a.index.intersection(b.index)
            for field in FIELDS:
                v,w = a.loc[common,field].to_numpy(),b.loc[common,field].to_numpy()
                if not np.allclose(v,w,atol=1e-10,rtol=1e-12,equal_nan=True):
                    issues.append(dict(symbol=symbol,kind=kind,field=field))
            extra.append(x[x.date>BOUND])
        more = pd.concat(extra,ignore_index=True)
        assert len(extra)==580 and not more.duplicated(KEY).any() and more.date.max()==LAST
        counts = {str(d.date()):int(n) for d,n in more.groupby('date').size().items()}
        cal = pd.to_datetime(pd.read_parquet(CAL).trade_date)
        assert set(more.date)==set(cal[(cal>BOUND)&(cal<=LAST)])
        joins[kind] = dict(rows=len(more),dates=counts,overlap_rows=sum(len(x) for x in prior.values()))
        if not issues:
            save(OUT/(kind+'.parquet'),pd.concat([old,more[old.columns]],ignore_index=True))
        print('checked',kind,len(more),'issues',len(issues),flush=True)
    save(OUT/'overlap.json',dict(issues=issues,joins=joins))
    assert not issues,(len(issues),issues[:3])
    save(OUT/'merged.json',dict(files={k:sha(OUT/(k+'.parquet')) for k in joins},
                                overlap=sha(OUT/'overlap.json')))


def snapshot():
    for k,h in read(OUT/'merged.json')['files'].items():
        assert sha(OUT/(k+'.parquet'))==h
    bundle = Path(__file__).with_name(BUNDLE.name)
    assert sha(bundle)==read(OUT/'ready.json')['package']
    folder = OUT/'builder'
    with zipfile.ZipFile(bundle) as b:
        b.extractall(folder)
    sys.path[:0] = [str(folder/'scripts'),str(folder/'src')]
    import build_dataset_snapshot as builder
    dest = OUT/'snapshot'
    if not dest.exists():
        tmp = OUT/('stage_'+uuid.uuid4().hex)
        print('building Q1',flush=True)
        builder.build(OUT/'raw.parquet',OUT/'hfq.parquet',UNIVERSE,CAL,'2026-12-12',tmp)
        tmp.rename(dest)
    m = read(dest/'manifest.json')
    assert m['builder_sha256']==read(OLD/'manifest.json')['builder_sha256']
    assert m['n_weeks']==1406 and m['n_stocks']==580 and m['quality_level']=='Q1'
    assert all(sha(dest/p)==h for p,h in m['files'].items())
    save(OUT/'built.json',dict(snapshot=sha(dest/'manifest.json'),id=m['snapshot_id']))
    print('Q1 built',m['snapshot_id'],flush=True)


def verify():
    dest = OUT/'snapshot'
    assert sha(dest/'manifest.json')==read(OUT/'built.json')['snapshot']
    a = pd.read_parquet(OLD/'weekly.parquet').set_index(KEY).sort_index()
    b = pd.read_parquet(dest/'weekly.parquet').set_index(KEY).sort_index()
    assert len(a)==1404*580 and len(b)==1406*580
    pd.testing.assert_frame_equal(a,b.loc[a.index,a.columns],rtol=1e-12,atol=1e-12,check_exact=False)
    for field in ['market_features.csv']:
        m,n = [pd.read_csv(p/field).set_index('date') for p in (OLD,dest)]
        pd.testing.assert_frame_equal(m,n.loc[m.index,m.columns],rtol=1e-12,atol=1e-12,check_exact=False)
    label = pd.read_parquet(OLD/'labels.parquet')
    old = label[label.valid].set_index(KEY).sort_index()
    new = pd.read_parquet(dest/'labels.parquet').set_index(KEY).sort_index()
    cols = ['ret','decision_at','entry_at','exit_at','label_available_at','valid']
    pd.testing.assert_frame_equal(old[cols],new.loc[old.index,cols],rtol=1e-12,atol=1e-12,check_exact=False)
    anchors = []
    for d in pd.date_range('2026-11-27',LAST,freq='W-FRI'):
        f = new.xs(d)
        n = int(f.valid.sum())
        assert len(f)==580
        item = dict(week=str(d.date()),valid=n)
        if d==pd.Timestamp('2026-11-27'):
            u = f.loc[f.valid,['entry_at','exit_at']].drop_duplicates()
            assert n>0 and len(u)==1
            start,end = u.iloc[0]
            assert (str(start.date()),str(end.date()))==('2026-11-30','2026-12-07')
            item.update(entry=str(start),exit=str(end))
        else:
            assert n==0
        anchors.append(item)
    meta = dict(weekly_prefix=len(a),valid_label_prefix=len(old),anchors=anchors,index=read(OUT/'index.json'),
                snapshot=sha(dest/'manifest.json'),acquired=sha(OUT/'acquisition.json'),overlap=sha(OUT/'overlap.json'))
    save(OUT/'complete.json',meta)
    print('verified',meta,flush=True)


if __name__=='__main__':
    stage = sys.argv[1]
    if stage=='publish':
        publish(Path(__file__),sys.argv[2],inputs,dict(preflight=['ready.json'],index=['index.json'],
            acquire=['acquisition.json','acquired.json'],merge=['merged.json','overlap.json','raw.parquet','hfq.parquet'],
            snapshot=['built.json','snapshot/manifest.json'],verify=['complete.json']),
            ['weekly_extension_a001_verify','market_bar_a001_build'],deps=[BUNDLE],
            protocol=PROTOCOL,packages=['akshare','requests'])
    else:
        {'preflight':preflight,'index':get_index,'acquire':acquire,'merge':merge,'snapshot':snapshot,
         'verify':verify}[stage]()


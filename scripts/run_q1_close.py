"""One market day appended to the fixed Q1 book. Before 18:00 Shanghai no request is allowed."""
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import importlib.metadata
import sys
import time
import uuid
import zipfile

import numpy as np
import pandas as pd

import run_q1_december as vendor
from hybrid_persistent import O,ROOT,OUT,read,save,cached,sha,publish

PROTOCOL = ROOT/'docs/research_20261214_q1_close_protocol.md'
CANDIDATE = ROOT/'docs/evidence/20261214_december_lock'
PRIOR = ROOT/'docs/evidence/20261213_q1_december'
BASE = O/'q1_december_v1/a001'
OLD = BASE/'snapshot'
BUNDLE = BASE/'source/q1_383992e210b828909f4a.zip'
RAW = OUT/'observations'
START,BOUND,LAST = map(pd.Timestamp,('2026-11-30','2026-12-11','2026-12-14'))
CUTOFF = pd.Timestamp('2026-12-15',tz='Asia/Shanghai')
READY = pd.Timestamp('2026-12-14 18:00',tz='Asia/Shanghai')
KEY,FIELDS = vendor.KEY,vendor.FIELDS
ENTRY = pd.Timestamp('2026-12-07 09:30',tz='Asia/Shanghai')
EXIT = pd.Timestamp('2026-12-14 09:30',tz='Asia/Shanghai')


def gate(now):
    if now.tzinfo is None or now<READY:
        raise ValueError('the 4 December decision label is not yet public')


def clock():
    ts = pd.Timestamp.now(tz='Asia/Shanghai')
    gate(ts)
    return ts


def account():
    meta = read(CANDIDATE/'archive.json')
    for name in ('summary.json','manifest.json','receipts.json'):
        assert sha(CANDIDATE/name)==meta[name]
    lock = O/'december_lock_v1'/read(CANDIDATE/'manifest.json')['attempt']
    assert sha(lock/'summary.json')==meta['summary.json']
    stamp = read(lock/'summary.json')
    assert pd.Timestamp(stamp['created'])<READY and stamp['before_label'] and stamp['days']==304
    for f,h in stamp['components'].items():
        assert sha(lock/f)==h
    return lock


def inputs():
    lock = account()
    m = read(OLD/'manifest.json')
    assert sha(OLD/'manifest.json')==read(BASE/'complete.json')['snapshot']==sha(PRIOR/'snapshot_manifest.json')
    assert sha(BUNDLE)==read(BASE/'ready.json')['package']
    assert all(sha(Path(p))==h for p,h in m['sources'].items())
    assert all(sha(OLD/p)==h for p,h in m['files'].items())
    assert sha(BASE/'source/run_q1_december.py')==sha(Path(vendor.__file__))
    assert sha(BASE/'source/run_q1_december.py')==read(BASE/'manifest.json')['files'][str(BASE/'source/run_q1_december.py')]
    return [OLD/'manifest.json',BASE/'complete.json',BASE/'ready.json',BASE/'manifest.json',PRIOR/'snapshot_manifest.json',
            BASE/'source/run_q1_december.py',*map(Path,m['sources']),*[OLD/f for f in m['files']],
            *[CANDIDATE/k for k in ('archive.json','summary.json','manifest.json','receipts.json')],
            lock/'summary.json',*[lock/f for f in read(lock/'summary.json')['components']]]


def preflight():
    ts = clock()
    inputs()
    universe = vendor.items()
    assert len(set(universe))==len(universe)==1160
    cal = pd.to_datetime(pd.read_parquet(vendor.CAL,columns=['trade_date']).trade_date)
    assert list(cal[(cal>BOUND)&(cal<=LAST)])==[LAST]
    assert read(OLD/'manifest.json')['n_weeks']==1406
    assert read(BASE/'ready.json')['akshare']==importlib.metadata.version('akshare')=='1.18.94'
    assert sha(Path(__file__).with_name(BUNDLE.name))==sha(BUNDLE)
    for k in ('raw','hfq'):
        overlap = pd.read_parquet(BASE/(k+'.parquet'),columns=KEY,filters=[('date','>=',START)])
        assert overlap.symbol.nunique()==580 and overlap.date.max()==BOUND
    RAW.mkdir(exist_ok=True)
    save(OUT/'ready.json',dict(time=ts.isoformat(),accounts=sha(account()/'summary.json'),package=sha(BUNDLE),
          provider=importlib.metadata.version('akshare'),tables=1160))
    print('after close, account and source clocks checked',flush=True)


def get_day(symbol,kind):
    clock()
    import akshare as ak
    code,exchange = symbol.split('.')
    name = {'SS':'sh','SZ':'sz'}[exchange]+code
    df = ak.stock_zh_a_daily(symbol=name,start_date=START.strftime('%Y%m%d'),
                             end_date=LAST.strftime('%Y%m%d'),adjust='hfq' if kind=='hfq' else '')
    if df is None or df.empty:
        raise ValueError('no vendor observation')
    x = df[['date',*FIELDS]].copy()
    x['date'] = pd.to_datetime(x.date)
    x['symbol'] = symbol
    assert x.date.is_unique and x.date.between(START,LAST).all() and (x.date<=BOUND).any()
    return x.sort_values('date').reset_index(drop=True)


def probe():
    clock()
    account()
    vendor.limits()
    symbol = vendor.items()[0][0]
    latest = [get_day(symbol,k).date.max() for k in ('raw','hfq')]
    print('latest dates only',*[str(x.date()) for x in latest],flush=True)
    if latest!=[LAST,LAST]:
        raise RuntimeError('daily observations not yet available')


def fetch(pair):
    symbol,kind = pair
    dest = RAW/f'{symbol}_{kind}.parquet'
    for n in range(4):
        try:
            df = cached(dest,lambda:get_day(symbol,kind))
            assert df.symbol.eq(symbol).all() and df.date.is_unique
            return dict(symbol=symbol,kind=kind,sha256=sha(dest),rows=len(df),new=int((df.date==LAST).sum()))
        except Exception as e:
            if n==3:
                return dict(symbol=symbol,kind=kind,error=type(e).__name__,reason=str(e)[:120])
            time.sleep(2**n)


def acquire():
    clock()
    assert read(OUT/'ready.json')['accounts']==sha(account()/'summary.json')
    rows = []
    with ProcessPoolExecutor(max_workers=3,initializer=vendor.limits) as pool:
        jobs = [pool.submit(fetch,item) for item in vendor.items()]
        for child in as_completed(jobs):
            row = child.result()
            rows.append(row)
            if len(rows)<=3 or len(rows)%10==0 or 'error' in row:
                print('received',len(rows),'of',len(jobs),'errors',sum('error' in r for r in rows),flush=True)
    rows.sort(key=lambda r:(r['symbol'],r['kind']))
    save(OUT/'acquisition.json',dict(provider='akshare.stock_zh_a_daily',tables=rows))
    errors = [r for r in rows if 'error' in r]
    assert not errors and len(rows)==1160,(len(errors),errors[:2])
    save(OUT/'acquired.json',dict(tables=len(rows),sha256=sha(OUT/'acquisition.json')))


def coverage(rows):
    names = {k:{r['symbol'] for r in rows if r['kind']==k and r['new']} for k in ('raw','hfq')}
    if names['raw']!=names['hfq'] or not names['raw']:
        raise ValueError('inconsistent universe on the additional date')
    if any(r['new'] not in (0,1) for r in rows):
        raise ValueError('unexpected number of additional bars')
    return names['raw']


def merge():
    clock()
    rows = read(OUT/'acquisition.json')['tables']
    names = coverage(rows)
    # Do not silently classify a slow, partial vendor response as a suspended security.
    missing = set(s for s,_ in vendor.items())-names
    if missing:
        vendor.limits()
        for name in sorted(missing):
            assert all(get_day(name,k).date.max()<=BOUND for k in ('raw','hfq'))
    save(OUT/'coverage.json',dict(count=len(names),no_bar=sorted(missing)))
    vendor.START,vendor.BOUND,vendor.LAST = START,BOUND,LAST
    vendor.BASE,vendor.RAW = BASE,RAW
    vendor.merge()
    assert not read(OUT/'overlap.json')['issues']
    for k,v in read(OUT/'overlap.json')['joins'].items():
        assert v['dates']=={'2026-12-14':len(names)}


def snapshot():
    clock()
    for k,v in read(OUT/'merged.json')['files'].items():
        assert sha(OUT/f'{k}.parquet')==v
    bundle = Path(__file__).with_name(BUNDLE.name)
    assert sha(bundle)==read(OUT/'ready.json')['package']
    folder = OUT/'builder'
    with zipfile.ZipFile(bundle) as z:
        z.extractall(folder)
    sys.path[:0] = [str(folder/'scripts'),str(folder/'src')]
    import build_dataset_snapshot as builder
    p = OUT/'snapshot'
    if not p.exists():
        tmp = OUT/('stage_'+uuid.uuid4().hex)
        builder.build(OUT/'raw.parquet',OUT/'hfq.parquet',vendor.UNIVERSE,vendor.CAL,'2026-12-15',tmp)
        tmp.rename(p)
    meta = read(p/'manifest.json')
    assert meta['quality_level']=='Q1' and (meta['n_stocks'],meta['n_weeks'])==(580,1406)
    assert meta['builder_sha256']==read(OLD/'manifest.json')['builder_sha256']
    assert all(sha(p/name)==h for name,h in meta['files'].items())
    save(OUT/'built.json',dict(snapshot=sha(p/'manifest.json'),id=meta['snapshot_id']))


def clocks(f):
    assert len(f)==580 and f.symbol.is_unique
    if not f.decision_at.eq(pd.Timestamp('2026-12-04 18:00',tz='Asia/Shanghai')).all():
        raise ValueError('unexpected decision')
    if not f.entry_at.eq(ENTRY).all() or not f.exit_at.eq(EXIT).all():
        raise ValueError('unexpected trade dates')
    eligible = f[f.valid]
    if not len(eligible) or not eligible.label_available_at.eq(READY).all():
        raise ValueError('wrong label clock')
    return len(eligible)


def verify():
    ts = clock()
    new = OUT/'snapshot'
    assert sha(new/'manifest.json')==read(OUT/'built.json')['snapshot']
    a,b = [pd.read_parquet(p/'weekly.parquet').set_index(KEY).sort_index() for p in (OLD,new)]
    assert len(a)==len(b)==1406*580
    pd.testing.assert_frame_equal(a,b,rtol=1.e-12,atol=1.e-12,check_exact=False)
    m,n = [pd.read_csv(p/'market_features.csv').set_index('date') for p in (OLD,new)]
    pd.testing.assert_frame_equal(m,n,rtol=1.e-12,atol=1.e-12,check_exact=False)
    anchor = pd.Timestamp('2026-12-04')
    past = [('date','<',anchor)]
    l,r = [pd.read_parquet(p/'labels.parquet',filters=past).set_index(KEY).sort_index() for p in (OLD,new)]
    pd.testing.assert_frame_equal(l,r,rtol=1.e-12,atol=1.e-12,check_exact=False)
    columns = KEY+['valid','decision_at','entry_at','exit_at','label_available_at']
    f = pd.read_parquet(new/'labels.parquet',columns=columns,filters=[('date','>=',anchor)])
    assert len(f)==1160 and not f.duplicated(KEY).any()
    k = clocks(f[f.date.eq(anchor)])
    assert not f[f.date>anchor].valid.any() and f.date.max()==BOUND
    assert read(new/'manifest.json')['valid_label_rows']==int(l.valid.sum())+k
    stats = dict(verified=ts.isoformat(),snapshot=sha(new/'manifest.json'),prefix=len(a),
        label_prefix=int(l.valid.sum()),matured=k,asof=READY.isoformat(),decision=str(anchor.date()),
        entry=ENTRY.isoformat(),exit=EXIT.isoformat(),pending='2026-12-11',pending_valid=0,
        accounts=read(OUT/'ready.json')['accounts'],coverage=read(OUT/'coverage.json'))
    save(OUT/'complete.json',stats)
    print('verified clocks and prefix',stats['prefix'],'newly resolved labels',k,flush=True)


if __name__=='__main__':
    stage = sys.argv[1]
    if stage=='publish':
        probe()
        needs = ['q1_december_a001_verify','december_lock_'+account().name+'_report']
        steps = dict(preflight=['ready.json'],acquire=['acquisition.json','acquired.json'],
             merge=['coverage.json','overlap.json','merged.json','raw.parquet','hfq.parquet'],
             snapshot=['built.json','snapshot/manifest.json'],verify=['complete.json'])
        publish(Path(__file__),sys.argv[2],inputs,steps,needs,
                deps=[BUNDLE,Path(vendor.__file__)],protocol=PROTOCOL,packages=['akshare','requests'])
    elif stage=='probe':
        probe()
    else:
        dict(preflight=preflight,acquire=acquire,merge=merge,snapshot=snapshot,verify=verify)[stage]()

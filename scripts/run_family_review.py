"""Read only the committed comparison snapshot and signed market clocks."""
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

import family_bands as bands
from hybrid_persistent import ROOT,OUT,read,save,sha,publish,cached

ARCH = ROOT/'docs/evidence'
PROTOCOL = ROOT/'docs/research_20261214_family_review_protocol.md'
SOURCE = ARCH/'20261214_family_review_source'
HTML = '6c6a655ee64b2f2ae5792035ea1486c1e51b58dd350dd4e969410fb98e91c264'
CSV = '463965cbf29db63a84ad5caf545dc3817bb1388faa4c4898fd41b3659d88d78d'
LENGTHS = (8,4,13)
STEPS = {f'w{n}':n for n in bands.N}


def store(path,data):
    if path.exists():
        assert path.read_bytes()==data, path
    else:
        temp = path.with_suffix('.part')
        temp.write_bytes(data)
        temp.replace(path)


def encode(data):
    return json.dumps(data,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode('utf8')


def parent_inputs(parent):
    if parent.name=='20261213_hybrid_oof':
        # The first batch predates archive.json. Both weekly and summary hashes are locked by the renderer.
        h = {'weekly.csv':'416be6300743f37253aae5d6208ddb1f0c2a316719532ae6187cb54b91904c6c',
             'summary.json':'da3813fbd69ceda10c01bdde572663f90a9ef4e35dca13eb26139aaed9eb3385',
             'receipts.json':'54438976f91b087468dc0fba9358968af62a98729d441f6b5babaaf40a57f023'}
        stamp = hashlib.sha256(encode(h)).hexdigest()
        files = [parent/k for k in h]
    else:
        h = read(parent/'archive.json')
        stamp = sha(parent/'archive.json')
        files = [parent/k for k in ('receipts.json','summary.json','archive.json')]
    assert all(sha(f)==h[f.name] for f in files if f.name!='archive.json')
    return stamp,files


def freeze():
    html = ROOT/'docs/strategy_comparison.html'
    table = ARCH/'20261213_strategy_view/comparison.csv'
    assert sha(html)==HTML and sha(table)==CSV
    s = html.read_text(encoding='utf8')
    doc = json.JSONDecoder().raw_decode(s[s.index('{"accounts":'):])[0]
    accounts = doc['accounts']
    assert len(accounts)==968
    SOURCE.mkdir(exist_ok=True)
    files = {}
    def keep(label,buf):
        store(SOURCE/label,buf)
        files[label] = sha(SOURCE/label)
    index = pd.DataFrame([dict(name=a['name'],arm=a['arm'],source=a['source'],n=a['n'],
                          dependency=a['dependency'],coverage=bands.eligible(a)) for a in accounts])
    assert not index.duplicated(['name','n']).any()
    keep('scope.csv',index.to_csv(index=False,lineterminator='\n').encode('utf-8-sig'))
    tags = set(index.loc[index.coverage.isin(['priced','weekly','base']),'source'])
    tags.update(['daily-marks-v1','paired-risk-v1','candidate-paths-v1'])
    dependencies = {}
    for k in sorted(tags):
        parent, = list(ARCH.glob('2026121?_'+k[:-3].replace('-','_')))
        stamp,_ = parent_inputs(parent)
        deps = read(parent/'receipts.json')
        assert all(r['state']=='done' and r['result']['exit_code']==0 for r in deps.values())
        dependencies[parent.name] = dict(hash=stamp,needs=list(deps)[-1])
    keys = ('net','mark_net','cagr','bp','sharpe','dd','mark')
    for n in bands.N:
        clock = doc['dailyDates'][str(n)]
        start = pd.Timestamp(clock[0]).replace(hour=9,minute=30)
        assert 9==start.hour
        out = []
        for a in accounts:
            if a['n']!=n or bands.eligible(a) not in ('base','priced','weekly'):
                continue
            first = {k:a[k] for k in ('arm','name','dependency','source','n')}
            first['v'] = {f:{k:a['v'][f].get(k) for k in keys} for f in bands.TIERS}
            out.append(first)
        sample = dict(first=start.strftime('%Y-%m-%d %H:%M'),dates=doc['dates'][str(n)],clock=clock,rows=out)
        keep(f'w{n}.json.gz',gzip.compress(encode(sample),mtime=0))
    manifest = dict(html=HTML,csv=CSV,files=files,parents=dependencies,scope=len(index))
    store(SOURCE/'archive.json',encode(manifest))
    print('frozen',sha(SOURCE/'archive.json'),len(dependencies),'upstream batches',flush=True)


def inputs():
    assert sha(SOURCE/'archive.json')=='0203e2a649d8c26bb46dbc36c6a6d3888df0b642b784d40faf012bec7980350e'
    q = read(SOURCE/'archive.json')
    assert q['html']==HTML and q['csv']==CSV and q['scope']==968
    files = bands.risk.source_files()+[SOURCE/'archive.json']
    for name,digest in q['files'].items():
        p = SOURCE/name
        assert sha(p)==digest
        files.append(p)
    for tag,meta in q['parents'].items():
        parent = ARCH/tag
        stamp,source = parent_inputs(parent)
        assert stamp==meta['hash']
        files.extend(source)
    for name in ('validation_BASE_10.csv','test_BASE_10.csv'):
        p = ARCH/'20261213_daily_marks'/name
        assert sha(p)==read(p.parent/'archive.json')[name]
        files.append(p)
    p = ARCH/'20261213_policy_rebuild/continuous_BASE_10.csv'
    assert sha(p)==read(p.parent/'archive.json')[p.name]
    return files+[p]


def sample(n):
    d = json.loads(gzip.decompress((SOURCE/f'w{n}.json.gz').read_bytes()))
    if n==302:
        path = ARCH/'20261213_policy_rebuild/continuous_BASE_10.csv'
    else:
        path = ARCH/'20261213_daily_marks'/(('validation' if n==153 else 'test')+'_BASE_10.csv')
    cal = pd.read_csv(path)
    cal = cal[cal.date.isin(d['dates'])]
    assert cal.date.unique().tolist()==d['dates'] and len(d['dates'])==n
    assert cal.time.str[:16].tolist()==[d['first'],*d['clock']]
    assert (cal.node=='week').sum()==n
    return d


def check():
    inputs()
    cases = {}
    for n in bands.N:
        d = sample(n)
        ends,days = bands.elapsed(d)
        assert ends[-1]==len(d['clock'])
        cases[n] = len(d['rows'])-1
        for a in d['rows']:
            for v in a['v'].values():
                bands.parse(v,ends,days)
        print('verified clock and statistics',n,len(d['rows']),flush=True)
    assert cases=={153:193,255:61,295:61,302:11}
    save(OUT/'ready.json',dict(accounts=cases,paths=bands.risk.check(),source=sha(SOURCE/'archive.json')))


def analyze(n):
    d = sample(n)
    files = {}
    for l in LENGTHS:
        dest = OUT/f'bands_{n}_{l}.parquet'
        result = cached(dest,lambda:bands.sample(d,l,progress=True))
        check = bands.count(result)
        assert check['accounts']==len(d['rows'])-1
        files[dest.name] = sha(dest)
    save(OUT/f'w{n}.json',files)


def report():
    files,tables = {},{}
    for n in bands.N:
        tables[n] = {}
        for name,digest in read(OUT/f'w{n}.json').items():
            p = OUT/name
            assert sha(p)==digest
            frame = pd.read_parquet(p)
            l, = frame.length.unique()
            assert frame.weeks.eq(n).all() and l in LENGTHS
            tables[n][int(l)] = bands.count(frame)
            files[name] = digest
    assert all(set(v)==set(LENGTHS) for v in tables.values())
    files.update({p.name:sha(p) for p in OUT.glob('*.json') if p.stem not in ('summary','jobs','manifest')})
    save(OUT/'summary.json',dict(windows=tables,source=sha(SOURCE/'archive.json'),files=files))
    print('all four windows and three lengths checked',flush=True)


if __name__=='__main__':
    task = sys.argv[1]
    if task=='freeze':
        freeze()
    elif task=='publish':
        jobs = dict(preflight=['ready.json'])
        for key,n in STEPS.items():
            jobs[key] = [f'{key}.json',*[f'bands_{n}_{l}.parquet' for l in LENGTHS]]
        jobs['report'] = ['summary.json']
        needs = sorted({row['needs'] for row in read(SOURCE/'archive.json')['parents'].values()})
        publish(Path(__file__),sys.argv[2],inputs,jobs,needs,protocol=PROTOCOL,
                deps=bands.risk.deps()+[Path(bands.__file__)])
    elif task in STEPS:
        analyze(STEPS[task])
    else:
        dict(preflight=check,report=report)[task]()

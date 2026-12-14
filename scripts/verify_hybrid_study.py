"""Read-only receipt/metric checks on finished batches plus immutable, portable evidence."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import time

import numpy as np
import pandas as pd
import psutil

ROOT = Path(__file__).resolve().parents[1]
QUEUE = ROOT/'outputs/research_worker_v1/queue'


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def assert_clear(destination):
    for p in (QUEUE/'state').glob('*.json'):
        state = read(p)
        if state.get('state') in ('running','waiting','recovering','waiting_gpu'):
            job = read(QUEUE/'inbox'/(state['id']+'.json'))
            inputs = read(Path(job['hash_manifest']))['files']
            if any(Path(f).is_relative_to(destination) for f in inputs):
                raise RuntimeError('active manifest includes evidence path')


def store(dest, name, data):
    p = dest/name
    if p.is_file():
        assert p.read_bytes()==data, p
        return
    tmp = p.with_suffix(p.suffix+'.part')
    tmp.write_bytes(data)
    tmp.replace(p)


def metrics(frame,rows):
    assert not frame.duplicated(['date','fee','arm']).any()
    assert (frame.long_w+frame.short_w<=1+1e-12).all()
    np.testing.assert_allclose(frame.net,frame.gross_ret-frame.trading_cost-frame.borrow_cost,atol=1e-12,rtol=0)
    np.testing.assert_allclose(frame.trading_cost,frame.turnover*frame.fee/10000,atol=1e-12,rtol=0)
    np.testing.assert_allclose(frame.borrow_cost,frame.short_w*np.where(frame.fee.eq(10),.0835,.12)*frame.borrow_days/365,atol=1e-12,rtol=0)
    assert len(rows)==len({(r['fee'],r['period'],r['arm']) for r in rows})
    for r in rows:
        g = frame[(frame.fee==r['fee'])&(frame.arm==r['arm'])]
        assert g.date.is_monotonic_increasing
        if r['period']=='early':
            g = g[g.date.dt.year < (2020 if g.date.dt.year.min()==2018 else 2026)]
        elif r['period']!='all':
            g = g[g.date.dt.year==int(r['period'])]
        assert r['weeks']==len(g)
        days = (g.exit_at.max()-g.entry_at.min()).total_seconds()/86400
        v = np.r_[0.,np.log1p(g.net).cumsum()]
        stats = [np.expm1(v[-1]*365.2425/days), g.net.mean()*1e4,
                 np.sqrt(52)*g.net.mean()/g.net.std() if g.net.std()>1e-12 else 0,
                 -np.expm1(v-np.maximum.accumulate(v)).min(),g.turnover.mean()]
        np.testing.assert_allclose(stats,[r[k] for k in ('cagr','bp','sharpe','dd','turn')],rtol=0,atol=1e-12)


def acceptance(root):
    jobs = read(root/'jobs.json')
    manifest = read(root/'manifest.json')
    for p,h in manifest['files'].items():
        assert sha(Path(p))==h,p
    hb = read(QUEUE/'state/heartbeat.json')
    assert time.time()-hb['heartbeat']<60 and hb['attempt']!=jobs[0]['attempt']
    seen = {}
    for job in jobs:
        k = job['id']
        assert read(QUEUE/f'inbox/{k}.json')==job
        s = read(QUEUE/f'state/{k}.json')
        result = read(QUEUE/f'commands/{k}.0.result.json')
        assert s['state']=='done' and s['exit_codes']==[0] and result['exit_code']==0
        assert s['job_digest']==result['job_digest'] and not s['missing_outputs']
        assert all(read(QUEUE/f'state/{d}.json')['state']=='done' for d in job.get('needs_states',[]))
        running = read(QUEUE/f'commands/{k}.0.running.json')
        assert running['job_digest']==s['job_digest']
        for proc in (running['wrapper'],running['child'],s['child']):
            if proc is None:
                continue
            assert not psutil.pid_exists(proc['pid']) or abs(psutil.Process(proc['pid']).create_time()-proc['create_time'])>1.
            assert not any(v['pid']==proc['pid'] and abs(v['create_time']-proc['create_time'])<1 for v in hb['children'])
        log = QUEUE.parent/f'logs/{k}.log'
        assert log.stat().st_mtime<=s['finished_at']+1
        for f in job['outputs']:
            p = Path(f)
            assert p.is_file() and p.stat().st_size>0,p
            if p.suffix=='.json':
                assert read(p) is not None
            elif p.suffix=='.parquet':
                assert len(pd.read_parquet(p))>0
        seen[k] = dict(state=s['state'],result=result,log_hash=sha(log),duration=round(s['finished_at']-running['wrapper']['create_time'],3))
    return seen


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('batch')
    parser.add_argument('attempt',nargs='?',default='a001')
    parser.add_argument('--date',default='20261213')
    args = parser.parse_args()
    assert re.fullmatch('[a-z0-9_]+',args.batch) and re.fullmatch('a[0-9]{3}',args.attempt)
    assert re.fullmatch('[0-9]{8}',args.date)
    root = ROOT/'outputs'/(args.batch+'_v1')/args.attempt
    dest = ROOT/'docs/evidence'/(args.date+'_'+args.batch)
    assert_clear(dest)
    checks = acceptance(root)
    data = read(root/'summary.json')
    for file,h in data['files'].items():
        assert sha(root/file)==h
    for key,rows in data.items():
        if key=='metrics' or key.endswith('_metrics'):
            prefix = key.removesuffix('metrics')
            metrics(pd.read_parquet(root/(prefix+'weekly.parquet')),rows)
    dest.mkdir(parents=True,exist_ok=True)
    outputs = {}
    for p in sorted(root.iterdir()):
        if p.suffix=='.json' and p.stat().st_size<4_000_000:
            outputs[p.name] = p.read_bytes()
        elif args.batch=='policy_rebuild' and p.name in ('continuous_observations.jsonl','validation_observations.jsonl'):
            frames = [json.loads(x) for x in p.read_text('utf8').splitlines()]
            assert len(frames)==(302 if p.name.startswith('continuous_') else 153)
            assert all(set(d)=={'date','active','old_long','b0','p6','t2','probability_up','trend','forecasts'} for d in frames)
            assert all(d['date']<='2026-11-27' for d in frames)
            assert sha(p)==data['files'][p.name]
            outputs[p.name] = p.read_bytes()
        elif p.suffix=='.parquet' and not re.fullmatch(r's[0-9]+_[0-9]+',p.stem):
            if args.batch=='december_book' and p.stem=='sealed':
                # The two unclosed weeks stay in the frozen local attempt only.
                continue
            frame = pd.read_parquet(p)
            if args.batch=='december_book' and 'date' in frame.columns:
                frame = frame.loc[frame['date']<=pd.Timestamp('2026-11-27')]
            if (len(frame)<15000 or (args.batch=='bce_timing' and p.stem in ('test_weekly','validation_weekly'))) and frame.shape[1]<=100:
                outputs[p.stem+'.csv'] = frame.to_csv(index=False,lineterminator='\n').encode('utf-8-sig')
    outputs['receipts.json'] = json.dumps(checks,indent=2).encode()
    for name,content in outputs.items():
        store(dest,name,content)
    hashes = {name:sha(dest/name) for name in outputs}
    store(dest,'archive.json',json.dumps(hashes,indent=2,sort_keys=True).encode())
    print(args.batch,args.attempt,len(checks),'jobs verified,',len(outputs),'files archived',hashes['manifest.json'])


if __name__=='__main__':
    main()

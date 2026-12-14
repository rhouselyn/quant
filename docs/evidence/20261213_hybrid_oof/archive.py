"""Validate terminal receipts and render the self-contained comparison from local ledgers."""
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import psutil

HERE = Path(__file__).resolve().parent
DOCS = HERE.parents[1]
O = DOCS.parent/'outputs'
WORKER = O/'research_worker_v1'
QUEUE = WORKER/'queue'
A = O/'hybrid_oof_v1/a001'
B = O/'hybrid_independent_v1/a001'


def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def archive(name, content):
    path = HERE/name
    if path.is_file():
        assert path.read_bytes() == content, path
    else:
        tmp = path.with_suffix(path.suffix+'.tmp')
        tmp.write_bytes(content)
        tmp.replace(path)


def receipt(root):
    summary = {}
    for job in read(root/'jobs.json'):
        name = job['id']
        assert read(QUEUE/f'inbox/{name}.json') == job
        state = read(QUEUE/f'state/{name}.json')
        result = read(QUEUE/f'commands/{name}.0.result.json')
        assert state['state']=='done' and state['exit_codes']==[0] and result['exit_code']==0
        assert state['job_digest']==result['job_digest'] and not state['missing_outputs']
        proc = state['child']
        assert not psutil.pid_exists(proc['pid']) or abs(psutil.Process(proc['pid']).create_time()-proc['create_time'])>1.
        log = WORKER/f'logs/{name}.log'
        assert log.stat().st_mtime <= state['finished_at']+1
        for file in job['outputs']:
            p = Path(file)
            if p.suffix == '.json':
                assert read(p)
            else:
                assert len(pd.read_parquet(p)) > 0
        summary[name] = dict(state=state['state'],result=result,log_sha256=sha(log),
                             elapsed_seconds=round(state['finished_at']-proc['create_time'],2))
    for file,h in read(root/'manifest.json')['files'].items():
        assert sha(Path(file)) == h, file
    for f in ('jobs.json','manifest.json','preflight.json'):
        archive(root.parent.name+'_'+f,(root/f).read_bytes())
    return summary


def main():
    hb = read(QUEUE/'state/heartbeat.json')
    assert time.time()-hb['heartbeat']<60 and not str(hb['attempt']).startswith(('hybrid_oof-','hybrid_independent-'))
    receipts = {**receipt(A), **receipt(B)}
    summary = read(B/'summary.json')
    for root, files in [(A,read(B/'upstream.json')), (B,summary['files'])]:
        for name, h in files.items():
            assert sha(root/name)==h, name
    for f in (A/'restore.json',B/'upstream.json',B/'summary.json',B/'fit.json'):
        archive(f.name,f.read_bytes())
    archive('receipts.json',json.dumps(receipts,indent=2).encode())
    w = pd.read_parquet(B/'weekly.parquet')
    v = pd.read_parquet(B/'explanation.parquet')
    assert len(w)==2448 and v.date.nunique()==len(v)==153
    mainfee = w[w.fee.eq(10)]
    full = mainfee[mainfee.arm.eq('full')]
    old = mainfee[mainfee.arm.eq('BCE')]
    v = v.merge(full[['date','switch_bp','edge_bp','target_long','target_short']],on='date',validate='one_to_one')
    v = v.merge(old[['date','target_long']].rename(columns={'target_long':'old_long'}),on='date',validate='one_to_one')
    active = v[v.both]
    np.testing.assert_allclose(active.edge_bp,active.gross_bp+active.borrow_bp-active.switch_bp)
    assert (active.edge_bp.gt(0)==active.target_long.eq(1)).all()
    np.testing.assert_allclose(w.net,w.gross_ret-w.trading_cost-w.borrow_cost,rtol=0,atol=1e-12)
    for name,frame in [('weekly',w),('explanation',v),('availability',pd.read_parquet(B/'availability.parquet'))]:
        archive(name+'.csv',frame.to_csv(index=False,lineterminator='\n').encode('utf-8-sig'))
    v.date = v.date.dt.strftime('%Y-%m-%d')
    net = {}
    for (fee,arm),g in w.groupby(['fee','arm']):
        assert g.date.dt.strftime('%Y-%m-%d').tolist()==v.date.tolist()
        net.setdefault(int(fee),{})[arm] = g.net.to_list()
        for year in [0,2018,2019,2020]:
            r = next(r for r in summary['results'] if (r['fee'],r['arm'],r['year'])==(fee,arm,year))
            z = g[g.date.dt.year==year] if year else g
            a = z.net.to_numpy()
            nav = np.r_[1.,(1+a).cumprod()]
            days = (z.exit_at.max()-z.entry_at.min()).total_seconds()/86400
            np.testing.assert_allclose([r['cagr'],r['sharpe'],r['max_drawdown'],r['weekly_bps']],
                [nav[-1]**(365.2425/days)-1,a.mean()/a.std(ddof=1)*np.sqrt(52),
                 (1-nav/np.maximum.accumulate(nav)).max(),a.mean()*1e4],atol=1e-12,rtol=0)
    cols = ['date','market','long','short','borrow_bp','switch_bp','edge_bp','real_long_bp',
            'real_short_bp','both','target_long','old_long']
    payload = dict(net=net,results=summary['results'],weeks=json.loads(v[cols].to_json(orient='records')))
    html = (HERE/'view.html').read_text(encoding='utf-8-sig').replace('__PAYLOAD__',json.dumps(payload,allow_nan=False))
    output = DOCS/'hybrid_independent_20261213.html'
    output.write_text(html,encoding='utf8',newline='\n')
    print('verified',list(receipts),sha(output))


if __name__=='__main__':
    main()

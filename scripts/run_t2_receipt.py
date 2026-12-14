"""Audit the actual 304-Friday raw panel separately from the 297-session ledger."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

import run_t2_retrieve as retrieve
from hybrid_persistent import O, OUT, ROOT, SEEDS, publish, read, save, sha

SOURCE = O/'t2_retrieve_v1/a001'
SNAP = O/'dataset_v2/standard_v1/snapshots/history'
FRAME = O/'p6_muon_linear_seeds_v1/orders/test/P6_MUON_SQRELU_linear/L20.parquet'
QUEUE = O/'research_worker_v1/queue'
REVISION = ROOT/'docs/research_20261213_tail_t2_recovery.md'


def inputs():
    files = retrieve.inputs()
    spec = retrieve.expected()
    assert read(SOURCE/'ready.json')==spec
    checks = read(SOURCE/'retrieved.json')
    assert checks=={v['path']:v['sha256'] for v in spec.values()}
    assert all(sha(SOURCE/name)==h for name,h in checks.items())
    assert sha(SNAP/'weekly.parquet')==read(SNAP/'manifest.json')['files']['weekly.parquet']
    ref = O/'hybrid_benchmark_v1/a001/manifest.json'
    assert sha(FRAME)==read(ref)['files'][str(FRAME)]
    return files+[SOURCE/f for f in ('ready.json','retrieved.json','jobs.json','manifest.json')]+[
        SOURCE/name for name in checks]+[SNAP/'manifest.json',SNAP/'weekly.parquet',FRAME,ref,
        QUEUE/'state/t2_retrieve_a001_verify.json',QUEUE/'commands/t2_retrieve_a001_verify.0.result.json',
        QUEUE.parent/'logs/t2_retrieve_a001_verify.log']


def preflight():
    import pyarrow.parquet as pq
    for seed in SEEDS:
        root = SOURCE/f's{seed}'
        lock = read(root/'lock.json')
        assert lock['seed']==seed and lock['validation_weeks']==153 and len(set(lock['short_epochs']))==3
        for f,h in [('config.yaml','config_sha256'),('preprocessing.json','preprocessing_sha256')]:
            assert sha(root/f)==lock[h]
        for e in lock['short_epochs']:
            assert sha(root/f'epoch_{e}.pt')==lock['checkpoint_sha256'][str(e)]
        assert sha(root/'history.parquet')==read(SOURCE/'retrieved.json')[f's{seed}/history.parquet']
        assert {'date','symbol','epoch','available','mu_log','scale_log','score'}<=set(pq.ParquetFile(root/'history.parquet').schema.names)
    failed = read(QUEUE/'state/t2_retrieve_a001_verify.json')
    assert failed['state']=='failed' and failed['exit_codes']==[1]
    assert 'x.date.nunique()==297' in (QUEUE.parent/'logs/t2_retrieve_a001_verify.log').read_text(encoding='utf8')
    save(OUT/'ready.json',dict(supersedes=failed['id'],parent=sha(SOURCE/'retrieved.json')))
    print('all five locks checked',flush=True)


def verify():
    raw = pd.read_parquet(SNAP/'weekly.parquet',columns=['date','symbol','observed'])
    raw = raw[raw.date>=pd.Timestamp('2021-01-08')]
    calendar = pd.DatetimeIndex(sorted(raw.date.unique()))
    assert calendar.equals(pd.date_range('2021-01-08','2026-10-30',freq='W-FRI'))
    closed = raw.groupby('date')['observed'].sum()
    closed = closed.index[closed==0]
    trade = pd.DatetimeIndex(sorted(pd.read_parquet(FRAME,columns=['date']).date.unique()))
    assert (len(calendar),len(closed),len(trade))==(304,6,297)
    assert calendar.difference(closed).drop(pd.Timestamp('2026-10-30')).equals(trade)
    idx = pd.MultiIndex.from_frame(raw[['date','symbol']]).sort_values()
    stats = []
    for seed in SEEDS:
        root = SOURCE/f's{seed}'
        lock = read(root/'lock.json')
        x = pd.read_parquet(root/'history.parquet',columns=['date','symbol','epoch','available','score'])
        x.date = pd.to_datetime(x.date)
        assert set(lock['short_epochs']).issubset(x.epoch.unique())
        assert not x.duplicated(['date','symbol','epoch']).any()
        for e,g in x.groupby('epoch'):
            assert pd.MultiIndex.from_frame(g[['date','symbol']]).sort_values().equals(idx)
            assert np.array_equal(g.available,np.isfinite(g.score))
            assert calendar.difference(pd.DatetimeIndex(g.loc[g.available,'date'].unique())).equals(closed)
        stats.append(dict(seed=seed,epochs=lock['short_epochs'],rows=len(x)))
        print('verified',stats[-1],flush=True)
    save(OUT/'complete.json',dict(files=read(SOURCE/'retrieved.json'),members=stats,
          closed=closed.strftime('%Y-%m-%d').tolist(),raw_weeks=len(calendar),calendar_weeks=len(trade),
          last_raw=str(calendar[-1].date()),supersedes='t2_retrieve_a001_verify'))


if __name__=='__main__':
    if sys.argv[1]=='publish':
        publish(Path(__file__),sys.argv[2],inputs,dict(preflight=['ready.json'],verify=['complete.json']),
            ['t2_retrieve_a001_preflight','t2_retrieve_a001_transfer'],
            deps=[Path(retrieve.__file__),retrieve.PROTOCOL],protocol=REVISION)
    else:
        {'preflight':preflight,'verify':verify}[sys.argv[1]]()

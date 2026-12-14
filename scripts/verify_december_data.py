"""Independent December data acceptance. Reads clocks and availability without scoring new outcomes."""
from collections import Counter
import json
from pathlib import Path
import re
import sys

import pandas as pd
import pyarrow.parquet as pq

from verify_hybrid_study import acceptance, assert_clear, read, ROOT, sha, store


def validate(root):
    snap = root/'snapshot'
    complete = read(root/'complete.json')
    acquired = read(root/'acquired.json')
    raw = read(root/'acquisition.json')
    overlap = read(root/'overlap.json')
    merged = read(root/'merged.json')
    built = read(root/'built.json')
    idx = read(root/'index.json')
    assert complete['acquired']==acquired['sha256']==sha(root/'acquisition.json')
    assert complete['overlap']==merged['overlap']==sha(root/'overlap.json')
    assert not overlap['issues'] and acquired['tables']==len(raw['tables'])==1160
    assert complete['index']==idx
    if idx['available']:
        assert idx['sha256']==sha(root/'399317.json') and idx['rows']>idx['common']
    assert built['snapshot']==sha(snap/'manifest.json')==complete['snapshot']
    m = read(snap/'manifest.json')
    assert (m['n_weeks'],m['n_stocks'],m['quality_level'])==(1406,580,'Q1')
    assert all(sha(snap/k)==v for k,v in m['files'].items())
    assert all(sha(Path(k))==v for k,v in m['sources'].items())
    names = set(pd.read_csv(ROOT/'data/sw_580_observed_features_2000_fri_path30/universe.csv').symbol)
    keys = {(r['symbol'],r['kind']) for r in raw['tables']}
    assert keys=={(s,k) for s in names for k in ('raw','hfq')}
    counts = Counter()
    for r in raw['tables']:
        p = root/'observations'/f"{r['symbol']}_{r['kind']}.parquet"
        assert r['sha256']==sha(p)==read(p.with_suffix('.sha256'))
        assert r['rows']==pq.read_metadata(p).num_rows
        counts[r['kind']] += r['new']
    for k,h in merged['files'].items():
        assert sha(root/f'{k}.parquet')==h
        join = overlap['joins'][k]
        assert counts[k]==sum(join['dates'].values())==join['rows']
        assert max(join['dates'])=='2026-12-11'
    assert complete['weekly_prefix']==1404*580
    assert pq.read_metadata(snap/'weekly.parquet').num_rows==1406*580
    # The independent gate never fetches the numeric return column of an unseen week.
    labels = pd.read_parquet(snap/'labels.parquet',columns=['date','symbol','decision_at','entry_at',
        'exit_at','label_available_at','valid'],filters=[('date','>=',pd.Timestamp('2026-11-27'))])
    assert len(labels)==1740 and not labels.duplicated(['date','symbol']).any()
    for anchor,(day,g) in zip(complete['anchors'],labels.groupby('date'),strict=True):
        assert set(g.symbol)==names and anchor['week']==str(day.date())
        assert g.valid.sum()==anchor['valid']
        if day==pd.Timestamp('2026-11-27'):
            f = g.loc[g.valid]
            assert len(f)>0 and (f.decision_at<f.entry_at).all() and (f.entry_at<f.exit_at).all()
            assert (f.exit_at<=f.label_available_at).all()
            assert (f.label_available_at<pd.Timestamp('2026-12-12',tz='Asia/Shanghai')).all()
            assert f.entry_at.dt.strftime('%Y-%m-%d').eq('2026-11-30').all()
            assert f.exit_at.dt.strftime('%Y-%m-%d').eq('2026-12-07').all()
        else:
            assert not g.valid.any()
    return dict(**complete,snapshot_id=m['snapshot_id'],weeks=m['n_weeks'],stocks=m['n_stocks'],
                input_tables=acquired['tables'],joins=overlap['joins'],verified_new_rows=dict(counts))


def main(attempt):
    assert re.fullmatch('a[0-9]{3}',attempt)
    root = ROOT/'outputs/q1_december_v1'/attempt
    dest = ROOT/'docs/evidence/20261213_q1_december'
    assert_clear(dest)
    receipts = acceptance(root)
    summary = validate(root)
    names = ['manifest','jobs','ready','acquisition','acquired','index','overlap','merged','built','complete']
    files = {n+'.json':(root/(n+'.json')).read_bytes() for n in names}
    files['snapshot_manifest.json'] = (root/'snapshot/manifest.json').read_bytes()
    files['summary.json'] = json.dumps(summary,indent=2).encode()
    files['receipts.json'] = json.dumps(receipts,indent=2).encode()
    dest.mkdir(parents=True,exist_ok=True)
    for k,v in files.items():
        store(dest,k,v)
    hashes = {k:sha(dest/k) for k in files}
    store(dest,'archive.json',json.dumps(hashes,indent=2,sort_keys=True).encode())
    print('verified',attempt,len(receipts),len(hashes),summary['anchors'],summary['verified_new_rows'])


if __name__=='__main__':
    main(sys.argv[1] if len(sys.argv)>1 else 'a001')


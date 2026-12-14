"""Independent time, coverage and worker receipts check. Never reads the new return column."""
from pathlib import Path
import re
import sys
import json
import pandas as pd
import pyarrow.parquet as pq

from verify_hybrid_study import acceptance,assert_clear,read,ROOT,sha,store


def validate(root):
    out = root/'snapshot'
    m = read(out/'manifest.json')
    sign = read(root/'complete.json')
    prior = ROOT/'outputs/q1_december_v1/a001/snapshot'
    assert sha(out/'manifest.json')==read(root/'built.json')['snapshot']==sign['snapshot']
    assert m['builder_sha256']==read(prior/'manifest.json')['builder_sha256']
    assert all(sha(Path(p))==h for p,h in m['sources'].items())
    assert all(sha(out/p)==h for p,h in m['files'].items())
    assert m['n_weeks']==1406 and m['n_stocks']==580 and m['quality_level']=='Q1'
    assert pq.read_metadata(out/'weekly.parquet').num_rows==sign['prefix']==1406*580
    candidates = ROOT/'docs/evidence/20261214_december_lock/summary.json'
    assert sha(candidates)==sign['accounts']
    time = pd.Timestamp('2026-12-14 10:00:00Z')
    assert pd.Timestamp(read(candidates)['created'])<time<=pd.Timestamp(read(root/'ready.json')['time'])
    assert pd.Timestamp(sign['verified'])>=time
    hashes = read(root/'merged.json')
    assert sha(root/'overlap.json')==hashes['overlap']
    overlap = read(root/'overlap.json')
    assert not overlap['issues']
    assert sha(root/'acquisition.json')==read(root/'acquired.json')['sha256']
    records = read(root/'acquisition.json')['tables']
    assert len(records)==1160
    names = set(pd.read_csv(ROOT/'data/sw_580_observed_features_2000_fri_path30/universe.csv').symbol)
    assert {(r['symbol'],r['kind']) for r in records}=={(k,j) for k in names for j in ('raw','hfq')}
    additions = {k:set() for k in ('raw','hfq')}
    last = pd.Timestamp('2026-12-14')
    for r in records:
        p = root/'observations'/f"{r['symbol']}_{r['kind']}.parquet"
        assert sha(p)==r['sha256']==read(p.with_suffix('.sha256'))
        df = pd.read_parquet(p,columns=['date','symbol'])
        assert len(df)==r['rows'] and df.symbol.eq(r['symbol']).all()
        assert df.date.max()<=last and df.date.is_unique
        assert int(df.date.eq(last).sum())==r['new']
        if r['new']:
            additions[r['kind']].add(r['symbol'])
    assert additions['raw']==additions['hfq']==names-set(sign['coverage']['no_bar'])
    for kind,items in additions.items():
        path = root/f'{kind}.parquet'
        assert sha(path)==hashes['files'][kind]
        assert overlap['joins'][kind]['dates']=={'2026-12-14':len(items)}
        df = pd.read_parquet(path,columns=['date','symbol'],filters=[('date','>=',last)])
        assert set(df.symbol)==items and df.date.eq(last).all() and df.symbol.is_unique
    known = ['date','symbol','decision_at','entry_at','exit_at','label_available_at','valid']
    labels = pd.read_parquet(out/'labels.parquet',columns=known)
    prev = pd.read_parquet(prior/'labels.parquet',columns=known)
    assert labels.valid.sum()==m['valid_label_rows']==prev.valid.sum()+sign['matured']
    l,r = [q.set_index(['date','symbol'],verify_integrity=True).sort_index() for q in (labels,prev)]
    assert l.index.equals(r.index)
    matured = l[l.valid&~r.valid].reset_index()
    assert len(matured)==sign['matured'] and set(matured.symbol)<=additions['raw']
    assert (l.valid>=r.valid).all()
    assert matured.date.eq(pd.Timestamp('2026-12-04')).all() and len(matured)>0
    assert matured.entry_at.eq(pd.Timestamp('2026-12-07 01:30Z')).all()
    assert matured.exit_at.eq(pd.Timestamp('2026-12-14 01:30Z')).all()
    assert matured.label_available_at.eq(time).all() and (matured.decision_at<matured.entry_at).all()
    not_due = labels[labels.date==pd.Timestamp('2026-12-11')]
    assert len(not_due)==580 and not not_due.valid.any() and not_due.exit_at.isna().all()
    return dict(**sign,snapshot_id=m['snapshot_id'],provider_files=len(records),joins=overlap['joins'])


def main(attempt):
    assert re.fullmatch('a[0-9]{3}',attempt)
    root = ROOT/'outputs/q1_close_v1'/attempt
    dest = ROOT/'docs/evidence/20261214_q1_close'
    assert_clear(dest)
    receipts = acceptance(root)
    info = validate(root)
    names = ('manifest','jobs','ready','acquisition','acquired','coverage','overlap','merged','built','complete')
    files = {f+'.json':(root/(f+'.json')).read_bytes() for f in names}
    files['summary.json'] = json.dumps(info,indent=2).encode()
    files['receipts.json'] = json.dumps(receipts,indent=2).encode()
    files['snapshot_manifest.json'] = (root/'snapshot/manifest.json').read_bytes()
    dest.mkdir(exist_ok=True)
    for k,v in files.items():
        store(dest,k,v)
    store(dest,'archive.json',json.dumps({k:sha(dest/k) for k in files},indent=2,sort_keys=True).encode())
    print('verified',len(receipts),'jobs',info['provider_files'],'files',info['matured'],'new labels, 0 pending valid')


if __name__=='__main__':
    main(sys.argv[1])

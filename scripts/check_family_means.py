"""Independent verification of simultaneous mean-return bands using block frequencies."""
from pathlib import Path
import gzip
import hashlib
import json
import math

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]/'docs/evidence'


def load_file(folder, manifest, name):
    data = (folder/name).read_bytes()
    assert hashlib.sha256(data).hexdigest()==manifest[name]
    return data


def design(n, length):
    # A draw is a frequency vector, including its partial last block.
    rng = np.random.default_rng(42)
    starts = rng.integers(n, size=(5000,math.ceil(n/length)))
    counts = np.zeros((5000,n),dtype=int)
    rows = np.arange(len(starts))
    for pos in range(n):
        counts[rows,(starts[:,pos//length]+pos%length)%n] += 1
    assert np.all(counts.sum(1)==n)
    return counts/n


def check():
    from io import BytesIO
    folder = ROOT/'20261214_family_review'
    source = ROOT/'20261214_family_review_source'
    meta = json.loads((folder/'archive.json').read_bytes())
    summary = json.loads(load_file(folder,meta,'summary.json'))
    raw = (source/'archive.json').read_bytes()
    assert summary['source']==hashlib.sha256(raw).hexdigest()
    count = 0
    max_error = 0.
    for key, window in summary['windows'].items():
        n = int(key)
        payload = json.loads(gzip.decompress(load_file(source,json.loads(raw)['files'],f'w{n}.json.gz')))
        obs = {(r['name'],int(f)):np.array(v['net']) for r in payload['rows'] for f,v in r['v'].items()}
        names = sorted(k for k in obs if k[0]!='混合基准')
        excess = np.column_stack([(obs[k]-obs['混合基准',k[1]])*1.e4 for k in names])
        actual = np.array([math.fsum(col)/n for col in excess.T])
        for length in (4,8,13):
            dest = f'bands_{n}_{length}.csv'
            frame = pd.read_csv(BytesIO(load_file(folder,meta,dest)))
            df = frame[frame.stat=='bp'].set_index(['name','fee']).sort_index()
            assert df.index.tolist()==names
            samples = design(n,length) @ excess
            std = samples.std(0,ddof=1)
            ok = std>1.e-8
            sol = np.percentile(np.max(np.abs(samples[:,ok]-actual[ok])/std[ok],axis=1),95)
            lo = np.where(ok,actual-std*sol,np.nan)
            hi = np.where(ok,actual+std*sol,np.nan)
            point = np.percentile(samples,[2.5,97.5],axis=0)
            entry = window[str(length)]
            assert abs(entry['bp_c']-sol)<1.e-7
            picked = sorted(name for name in set(x[0] for x in names)
                            if min(lo[names.index((name,f))] for f in (10,30))>1.e-10
                            and all(ok[names.index((name,f))] for f in (10,30)))
            assert picked==entry['bp_family']
            for field,arr in [('value',actual),('sd',std),('point_lower',point[0]),
                              ('point_upper',point[1]),('bp_lower',lo),('bp_upper',hi)]:
                np.testing.assert_allclose(df[field],arr,atol=1.e-7,rtol=0.,equal_nan=True)
                max_error = max(max_error,float(np.nanmax(np.abs(df[field]-arr))))
            count += len(df)
    assert count==1956
    print('12 synchronized bands verified',count,'comparisons, largest difference',max_error)


if __name__=='__main__':
    check()

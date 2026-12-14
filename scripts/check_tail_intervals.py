"""Reconstruct the two published TAIL intervals, including the weekly ledgers."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import audit_b0_long_transfer as book

EVIDENCE = Path(__file__).resolve().parents[1] / 'docs/evidence'
OUT = EVIDENCE/'20261213_strategy_view/tail_intervals.json'


def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def verify():
    receipt = read(book.RECEIPT)
    old = read(book.OUT)
    folder = EVIDENCE/'20261213_sleeve_factorial'
    archive = read(folder/'archive.json')
    assert book.digest(folder/'summary.json') == archive['summary.json']
    latest = read(folder/'summary.json')
    rows = []
    for phase in ('validation', 'test'):
        original, _, _, _ = book.rebuild(phase, receipt['result']['files'])
        name = phase+'_weekly.csv'
        assert book.digest(folder/name) == archive[name]
        df = pd.read_csv(folder/name, parse_dates=['date'])
        for fee in book.FEES:
            errors = []
            for key, arm in (('BASE', 'BASE'), ('LONG_WEIGHTS', 'TAIL')):
                rebuilt = original[fee, key]
                g = df[(df.arm == arm) & (df.fee == fee)].set_index('date')
                assert rebuilt.index.equals(g.index)
                for col in ('entry_at', 'exit_at'):
                    assert np.array_equal(pd.to_datetime(g[col], utc=True), pd.to_datetime(rebuilt[col], utc=True))
                errors.append(float(np.abs(rebuilt[list(book.MEASURES)]-g[list(book.MEASURES)]).to_numpy().max()))
            assert max(errors) < 1e-12
            diff = (original[fee, 'LONG_WEIGHTS'].net-original[fee, 'BASE'].net).to_numpy()*1e4
            n = len(diff)
            a, = [r for r in old['metrics'] if r['period']=='all' and r['phase']==phase and
                  r['arm']=='LONG_WEIGHTS' and r['fee']==fee]
            b, = [r for r in latest[phase+'_metrics'] if r['period']=='all' and r['arm']=='TAIL' and r['fee']==fee]
            np.testing.assert_allclose([a['mean_delta_bps'], b['delta']], diff.mean(), rtol=0, atol=1e-10)
            values = dict(phase=phase, fee=fee, weeks=n, max_ledger_error=max(errors), delta_bp=float(diff.mean()))
            for method, end, interval in [('moving', n-7, [a['mean_lo_bps'], a['mean_hi_bps']]),
                                           ('circular', n, b['ci'])]:
                starts = np.random.default_rng(42).integers(0, end, size=(5000,(n+7)//8,1))
                indices = ((starts+np.arange(8)) % n).reshape(5000,-1)[:,:n]
                bands = np.quantile(diff[indices].mean(axis=1), [.025, .975])
                np.testing.assert_allclose(bands, interval, atol=1e-10, rtol=0)
                values[method] = bands.tolist()
            rows.append(values)
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--write', action='store_true')
    result = json.dumps(verify(), allow_nan=False, indent=2)+'\n'
    if parser.parse_args().write:
        with OUT.open('x', encoding='utf8', newline='\n') as f:
            f.write(result)
    else:
        assert OUT.read_text(encoding='utf8') == result
    print(result)


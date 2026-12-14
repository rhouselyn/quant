"""Reconcile signed cross-list attribution with the original pooled stock and cash account tapes."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

import hybrid_portfolio as book

DOC = Path(__file__).resolve().parents[1]/'docs/evidence'
SRC = DOC/'20261214_bce_transfer'
REF = DOC/'20261214_bce_timing'


def archived(folder,name):
    hashes = json.loads((folder/'archive.json').read_text('utf8'))
    file = folder/name
    assert hashlib.sha256(file.read_bytes()).hexdigest()==hashes[name]
    return file


def verify_phase(phase,summary):
    baskets = pd.read_csv(archived(SRC,'baskets.csv'),parse_dates=['date']).set_index('date')
    report = pd.read_csv(archived(SRC,phase+'_components.csv'),parse_dates=['date'])
    weekly = pd.read_csv(archived(REF,phase+'_weekly.csv'),parse_dates=['date'])
    r,active = book.roster(phase)
    candidates = r.groupby('date').symbol.apply(set)
    frame = pd.read_parquet(book.frame_path(phase))
    frame = frame.loc[frame.date.isin(active.index[active])]
    errors = []
    for fee in (10,30):
        data = report.loc[report.fee==fee].set_index('date')
        def ledger(k):
            return weekly.loc[(weekly.fee==fee)&(weekly.arm==k)].set_index('date')
        baseline,other = ledger('BASE'),ledger('BASE__YEAR')
        l,s = ledger('BASE__LONG'),ledger('BASE__SHORT')
        assert active.index.equals(data.index) and len(data)==len(baseline)==len(other)
        np.testing.assert_array_equal(active,data.active)
        diff = baseline.long_target-other.long_target
        gap = l.gross_ret-s.gross_ret+s.borrow_cost
        errors.append((gap-data.real).abs().max())
        target = baseline.net-other.net
        for prefix in ('','median_'):
            m = data[prefix+'market'].fillna(0.)
            expected = {'common':diff*(l.long_w+s.short_w)*m,'borrow':diff*s.borrow_cost,
                 'long_residual':diff*(l.gross_ret-l.long_w*m),'short_residual':diff*(-s.gross_ret-s.short_w*m),
                 'turnover':other.trading_cost-baseline.trading_cost,'net':target}
            for k,v in expected.items():
                actual = data[prefix+k]
                assert v.notna().all() and actual.notna().all()
                errors.append((v-actual).abs().max())
            errors.append((sum(v for k,v in expected.items() if k!='net')-target).abs().max())
        assert max(errors)<1e-11
        if fee==10:
            groups = {d:g for d,g in frame.loc[frame.long_entry&np.isfinite(frame.score_long)].groupby('date')}
            for d in active.index[active]:
                day = groups[d]
                exclude = candidates[d].union(baskets.loc[d,'longs'].split('|'),baskets.loc[d,'shorts'].split('|'))
                valid = day[~day.symbol.isin(exclude)].long_r
                assert data.loc[d,'outside']==len(valid)>0
                v = valid.to_numpy(copy=True)
                v[~np.isfinite(v)] = 0.
                np.testing.assert_allclose([data.loc[d,'market'],data.loc[d,'median_market']],
                                           [np.mean(v),np.median(v)],atol=1.e-12,rtol=0.)
        for n in ([153] if phase=='validation' else [295,255]):
            row, = [q for q in summary['rows'] if q['weeks']==n and q['fee']==fee]
            sub = data.iloc[:n]
            for k,v in row['account'].items():
                if k in sub:
                    np.testing.assert_allclose(sub[k].mean()*1.e4,v['bp'],rtol=0.,atol=1.e-9)
            q = sub[sub.active]
            for label in ('proxy','old_exec','real'):
                truth = q[label].to_numpy()>0.
                for k in ('average','z42','z43','z44'):
                    guesses = q[k].to_numpy()>0.
                    ok = guesses==truth
                    source = row['accuracy']['all'][label][k]
                    assert source['short']==int(sum(~guesses)) and source['n']==len(q)
                    parts = [ok.mean(),.5*(ok[truth].mean()+ok[~truth].mean()),np.average(ok,weights=q[label].abs())]
                    np.testing.assert_allclose(parts,[source[s] for s in ('hit','balanced','weighted')],atol=1.e-11,rtol=0.)
    print(phase,'checked',len(data),'weeks, largest decomposition residual',max(errors))


if __name__=='__main__':
    summary = json.loads(archived(SRC,'summary.json').read_text('utf8'))
    for key in ('validation','test'):
        verify_phase(key,summary)

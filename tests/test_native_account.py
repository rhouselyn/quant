from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import run_native_account as account
import native_eval as ev


def names():
    t = pd.Timestamp('2020-01-03')
    rows = []
    for seed,direction,share in ((42,1.,.75),(43,1.,.55),(44,-1.,.20)):
        for j in range(30):
            side = 1 if j<20 else -1
            rows.append(dict(date=t,seed=seed,side=side,symbol=str((j+seed)%30),share=share,d=direction,
                             target=share/20 if side==1 else (1.-share)/10))
    return pd.DataFrame(rows)


def test_accounts_have_common_nominal_and_distinct_control_semantics():
    v = names()
    frames = [account.intent(v,k,k) for k in ('actual','gate','hard','half')]
    dates = pd.DatetimeIndex(v.date.unique())
    result = ev.combine(frames,dates,['actual','gate','hard','half'])
    y = result['allocation'].set_index('arm')
    assert np.isclose(y.loc['hard','long_target'],2./3.)
    assert np.isclose(y.loc['half','long_target'],.5)
    assert np.isclose(y.loc['actual','long_target'],.5)
    pd.testing.assert_frame_equal(frames[0].drop(columns='arm'),frames[1].drop(columns='arm'))
    assert (result['intents'].groupby(['arm','date','symbol']).side.nunique()>1).any()
    assert len(set(account.ACCOUNTS))==len(account.ACCOUNTS)==25
    assert len(set(account.COMPARISONS))==len(account.COMPARISONS)


def test_fails_closed_if_duplicate_or_corrupt_weight():
    v = names()
    d = pd.DatetimeIndex(v.date.unique())
    f = account.intent(v,'ALT')
    with pytest.raises(AssertionError):
        ev.combine([f,f],d,['ALT'])
    with pytest.raises(ValueError):
        ev.combine([f.assign(target=-1.)],d,['ALT'])
    with pytest.raises(AssertionError):
        ev.combine([f.assign(target=f.target*.98)],d,['ALT'])


def test_seal_is_repeatable_and_detects_future_rewrite(tmp_path,monkeypatch):
    monkeypatch.setattr(ev,'OUT',tmp_path)
    x = dict(intents=account.intent(names(),'ALT'))
    ev.store('validation',x)
    ev.verify('validation',x)
    ev.store('validation',x)
    ev.verify('validation',x)
    x['intents'].iloc[0,-2] += .001
    with pytest.raises(AssertionError):
        ev.verify('validation',x)

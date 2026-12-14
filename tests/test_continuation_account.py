from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import continuation_account as acc
import continuation_audit as audit


def test_sealed_paths_require_one_matching_entry():
    proof = dict(components={'sealed/targets.parquet':'a'},files={r'sealed\targets.parquet':'a'})
    assert acc.sealed_sha(proof)=='a'
    with pytest.raises(AssertionError):
        acc.sealed_sha(dict(proof,files={'sealed/targets.parquet':'b'}))
    for q in ({'targets.parquet':'a'},{'other/targets.parquet':'a'},
              {'sealed/targets.parquet':'a',r'sealed\targets.parquet':'a'}):
        with pytest.raises(ValueError):
            acc.sealed_sha(dict(proof,components=q))


def test_signed_recursion_and_missing_exit():
    dates = pd.date_range('2022-02-11',periods=3,freq='W-FRI')
    entry = (dates+pd.Timedelta(days=3,hours=9,minutes=30)).tz_localize('Asia/Shanghai')
    raw = pd.DataFrame(dict(date=dates,symbol='A',decision_at=dates.tz_localize('Asia/Shanghai'),
             entry_at=entry,exit_at=entry+pd.Timedelta(days=7),borrow_days=7.,
             long_entry=[True,True,False],short_entry=True,long_close=False,short_close=False,short_ok=True,
             long_r=[.1,np.nan,.07],short_r=[.1,np.nan,.07]))
    g = pd.DataFrame([dict(date=d,symbol='A',side=k,target=v)
                      for d in dates for k,v in ((1,.7),(-1,.3))])
    tape = acc.book.Tape(raw,dates)
    target = tape.dense(g)
    for f,rate in acc.book.COSTS:
        for penalty in (0.,.2):
            z = tape.replay(target,f,rate,penalty)
            assert acc.book.assert_same(z,acc.manual(g,raw,f,rate,penalty))<1e-12
            np.testing.assert_allclose(z.gross_ret,[.04,-penalty,-.021],rtol=0.,atol=1e-12)
            assert z.long_w.iloc[2]==0 and z.short_w.iloc[2]==.3
            assert z.turnover.iloc[2]>.7
            assert audit.subset(z.iloc[1:])['compound']==pytest.approx(np.prod(1+z.net.iloc[1:])-1)


def test_short_history_prior_is_unique():
    arms = list(acc.ARMS+acc.GUARDS)
    spec = dict(head=None,extra=[],arms=arms)
    assert all(a[1]!='test_weekly.parquet' for a in acc.upstream(spec,302).values())
    spec = dict(head='ROOT',extra=['XTAIL'],arms=arms+['ROOT','XTAIL'])
    assert acc.upstream(spec,302)['ROOT']==('matched_loss','test_weekly.parquet')
    assert set(acc.upstream(spec,303).values())=={('candidate_extension','continuous_weekly.parquet')}
    with pytest.raises(AssertionError):
        acc.upstream(dict(spec,arms=arms),303)


def test_read_only_through_last_closed_date(tmp_path,monkeypatch):
    dates = list(pd.date_range('2021-01-08',periods=300,freq='W-FRI'))+[acc.END[302]-pd.Timedelta(days=7),
             acc.END[302],acc.END[303],acc.END[303]+pd.Timedelta(days=7)]
    monkeypatch.setattr(acc,'OUT',tmp_path)
    monkeypatch.setattr(acc,'run',lambda tag:tmp_path)
    (tmp_path/'sealed').mkdir()
    p = tmp_path/'sealed/targets.parquet'
    # The final row is deliberately invalid. Admitting that day must break the invariant.
    pd.DataFrame(dict(date=dates,symbol='A',arm='BASE',side=1,target=[1.]*303+[np.nan])).to_parquet(p)
    acc.save(tmp_path/'ready.json',dict(targets=acc.sha(p),arms=['BASE']))
    for n in (302,303):
        d = acc.intent(n)
        assert len(d)==n and d.date.max()==acc.END[n] and d.target.eq(1.).all()
    p.write_bytes(p.read_bytes()+b'!')
    with pytest.raises(AssertionError):
        acc.intent(302)

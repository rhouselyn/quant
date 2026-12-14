from pathlib import Path
import sys

import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import run_q1_close as run


def test_information_gate_precedes_endpoint(monkeypatch):
    t = run.READY
    run.gate(t)
    run.gate(t.tz_convert('UTC'))
    for stamp in [t-pd.Timedelta(seconds=1),t.tz_localize(None)]:
        with pytest.raises(ValueError):
            run.gate(stamp)
    def stop():
        raise ValueError('too early')
    monkeypatch.setattr(run,'clock',stop)
    for fn in (run.acquire,run.preflight,run.verify,run.probe,run.merge,run.snapshot):
        with pytest.raises(ValueError,match='too early'):
            fn()
    with pytest.raises(ValueError,match='too early'):
        run.get_day('dummy','raw')


def test_coverage_and_maturity_must_agree():
    rows = [dict(symbol='a',kind=k,new=1) for k in ('raw','hfq')]
    assert run.coverage(rows)=={'a'}
    for n in (0,2):
        with pytest.raises(ValueError):
            run.coverage([rows[0],dict(rows[1],new=n)])
    labels = pd.DataFrame(dict(symbol=range(580),decision_at=pd.Timestamp('2026-12-04 18:00',tz='Asia/Shanghai'),
            entry_at=run.ENTRY,exit_at=run.EXIT,label_available_at=run.READY,valid=True))
    assert run.clocks(labels)==580
    for key in ('entry_at','decision_at','exit_at','label_available_at'):
        q = labels.copy()
        q.at[0,key] += pd.Timedelta(seconds=1)
        with pytest.raises(ValueError):
            run.clocks(q)
    with pytest.raises(ValueError):
        run.clocks(labels.assign(valid=False))

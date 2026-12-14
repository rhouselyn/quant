from pathlib import Path
import sys

import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import supplement_accounts as supplement


def test_eligibility_is_same_gate_and_excludes_replicate():
    s = dict(selected=['PULSE','UNION','SPLIT','DEPTH'],full=['PULSE','SPLIT'],watch=['UNION'])
    for phase in ('validation','test'):
        s[phase+'_verdict']={k:dict(full=k in s['full'],watch=k in s['watch']) for k in s['selected']}
    s['validation_verdict']['DEPTH']['full'] = True
    s['test_verdict']['DEPTH']['watch'] = True
    assert supplement.selected('plain',s)==['UNION','SPLIT']
    s['full'].append('DEPTH')
    with pytest.raises(AssertionError):
        supplement.selected('plain',s)


def test_clock_and_reference():
    assert supplement.parent('dual',302,'ROOT')==('candidate_extension','continuous',302)
    assert supplement.parent('dual',302,'XBOTH')==('sync_guard','test',295)
    assert supplement.parent('plain',303,'SPLIT')==('plain_extension','continuous',302)
    assert supplement.parent('dual',303,'TAIL')==('close_ledger','continuous',303)
    assert supplement.a.END[303]==pd.Timestamp('2026-12-04')


def test_signed_prefix_invariant_to_row_order():
    a = supplement.a
    source = a.run('december_lock')
    expected = a.read(source/'summary.json')['targets']['BASE']['302']
    v = pd.read_parquet(source/'sealed/targets.parquet',filters=[('arm','=','BASE'),('date','<=',a.END[302])])
    assert supplement.digest(v.iloc[::-1])==expected
    v.loc[v.index[-1],'target'] *= .9
    assert supplement.digest(v)!=expected

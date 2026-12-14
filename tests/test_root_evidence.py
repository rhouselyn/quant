from pathlib import Path
import sys

import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import root_evidence as review


def data():
    return pd.DataFrame([dict(slot=s,init=i,weeks=n,fee=f,family=g,
                              old_bp=0.,new_bp=int(g=='fresh'),changes=0,
                              bp=1.,annual_pp=1.,sharpe=0.,week_saved_pp=0.,mark_saved_pp=0.,within=True)
                  for i in review.IDS for s in review.SLOTS for g in review.FAMILIES
                  for n in (153,255,295) for f in (10,30)])


def test_exact_pairs_and_thresholds():
    a = data().sample(frac=1.,random_state=13)
    frame = review.assemble(a)
    fit = review.evaluate(frame)
    assert fit['last']['substitution']['stable']
    assert fit['selected']['root']['passed'] and not fit['selected']['bce']['passed']
    for limit in (13,14):
        use = frame.slot.eq('selected')&frame.init.le(limit)&frame.weeks.eq(255)&frame.fee.eq(30)
        frame.loc[use,'root_gain'] = 0.
        q = review.evaluate(frame)
        assert q['selected']['root']['passed']==(limit==13)
        assert q['last']['root']['passed']
    with pytest.raises(AssertionError):
        review.assemble(a.iloc[1:])
    with pytest.raises(ValueError):
        review.assemble(pd.concat([a,a]))
    with pytest.raises(ValueError):
        review.evaluate(frame[frame.init>1])

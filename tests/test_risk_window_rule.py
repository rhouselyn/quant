from pathlib import Path
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from risk_window_rule import assess


def test_two_horizons_and_reversal():
    a = [.01]*252+[.03]*15+[-.02]*5
    q = assess(a,[-x for x in a],-.03,1)
    assert q['WEEK']==q['BOTH']==q['RELATIVE']==0.
    assert q['h20']==.25 and q['main_return']>q['other_return']
    a = [.01]*252+[.03]*20
    q = assess(a,[-x for x in a],-.03,1)
    assert q['WEEK']==q['BOTH']==q['RELATIVE']==.25
    q = assess(a,[-x for x in a],.03,1)
    assert q['WEEK']==q['BOTH']==q['RELATIVE']==0.


def test_recent_shock_and_borrowing():
    a = [.02]*252+[0.]*15+[.03]*5
    q = assess(a,a,-.01,-1)
    assert q['WEEK']==pytest.approx(1/6)
    assert q['h20']==q['BOTH']==0.
    assert q['main_return']-q['other_return']==pytest.approx(-.12*7/365)
    q = assess(a,a,-.01,1)
    assert q['main_return']-q['other_return']==pytest.approx(.12*7/365)


def test_fixed_reference_and_no_imputed_future():
    a = [.03]*252+[.08]*15+[0.]*5
    b = [.03]*252+[.20]*15+[0.]*5
    assert assess(a,a,-.1,1)['q5']==assess(b,b,-.1,1)['q5']
    with pytest.raises(ValueError):
        assess(a[:-1],a,-.1,1)
    with pytest.raises(ValueError):
        assess(a,[float('nan')]+b[1:],-.1,1)
    assert assess([0.]*272,a,-.1,1)['WEEK']==0.

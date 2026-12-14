from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import stock_support as s
import rotation_trial as trial


def test_neutral_and_support_shift():
    w = [.5,.3,.2]
    votes = [[1,1,0],[1,0,1],[1,0,1]]
    np.testing.assert_array_equal(s.tilt(w,votes,[1./3]*3)[0],w)
    f,d = s.tilt(w,votes,[.75,.05,.2])
    assert f[1]>.3 and f[2]<.2 and d[0]==0. and abs(f.sum()-1.)<1.e-13
    with pytest.raises(ValueError):
        s.tilt(w,votes,[0.,.5,.5])


def test_nested_follow_and_inverse():
    ascending,reverse = [s.ballots(np.arange(25),v) for v in ('FOLLOW','REVERSE')]
    np.testing.assert_allclose(ascending[0].reshape(5,3).sum(1),ascending[1])
    np.testing.assert_allclose(reverse[0],ascending[0][::-1])
    np.testing.assert_allclose(reverse[1],ascending[1][::-1])
    a,b = s.ballots(np.zeros(25),'REVERSE')
    np.testing.assert_allclose(a,1/15)
    np.testing.assert_allclose(b,1/5)


def test_tail_is_an_extra_comparator():
    rows,paths = [],[]
    for fee in (10,30):
        for k,v in [('BASE',0),('FIRST',1),('SECOND',2),('TAIL',1.5)]:
            for p in ('all','early','2020'):
                rows.append(dict(arm=k,fee=fee,period=p,cagr=.4+v*.01,bp=70+v,delta=v,vs_tail=v-1.5,
                                 dd=.2-v*.01,sharpe=1.4+v*.01,turn=1.))
                paths.append(dict(arm=k,fee=fee,period=p,stress=False,dd=.25-v*.01))
    d = dict(metrics=rows,paths=paths)
    assert trial.decide(['FIRST'],d,'validation')['selected']==['FIRST']
    assert trial.decide(['FIRST'],d,'validation',True)['selected']==[]
    assert trial.decide(['FIRST','SECOND'],d,'validation',True)['selected']==['SECOND']

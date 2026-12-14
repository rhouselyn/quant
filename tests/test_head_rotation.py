from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from run_head_rotation import combine


def test_vote_exposure_and_signed_logit_differ():
    net = np.array([[.1,.2,.3],[np.nan]*3])
    z = [.2,.3,-3.]
    assert combine(z,net,[0],'MIX','RANK')[0]==.5
    assert combine(z,net,[0],'LOG','RANK')[0]==0.
    assert combine(z,net,[0],'MIX','WIN')[0]==0.
    np.testing.assert_allclose(combine(z,net,[0],'LOG','RANK')[1],[1/6,2/6,3/6])


def test_empty_history_and_ties():
    net = np.array([[.3,.3,.1]])
    z = [-2.,2.,.2]
    assert combine(z,net,[],'LOG','WIN')[0]==1.
    assert combine(z,net,[],'MIX','WIN')[0]==2/3
    assert combine(z,net,[0],'LOG','WIN')[0]==0.
    assert combine(z,net,[0],'MIX','WIN')[0]==.5
    np.testing.assert_array_equal(combine(z,net,[0],'MIX','WIN')[1],[.5,.5,0.])


def test_full_net_growth_across_window():
    net = [[.5,.1,.02],[-.4,.01,.02],[np.nan]*3]
    z = [-.2,1.,-1.]
    assert combine(z,net,[0,1],'LOG','WIN')[0]==1.
    with pytest.raises(ValueError):
        combine(z,net,[0,1,2],'MIX','WIN')
    for k in ([],[0],[0,1]):
        for mode in ('LOG','MIX'):
            assert combine([0.,-1.,0.],net,k,mode,'RANK')[0]==0.
            assert combine([.01,.1,.1],net,k,mode,'RANK')[0]==1.

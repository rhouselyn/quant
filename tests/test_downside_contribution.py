from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import downside_contribution as module


def test_contributions_are_signed_scale_derivatives():
    assert module.checks()
    rng = np.random.default_rng(665)
    r = rng.normal(0,.03,(60,20))
    v = np.ones(20)/20
    for s in (-1,1):
        w,c = module.size(r,s)
        var = lambda z: np.mean(np.minimum((r*s)@z,0.)**2)
        d = 1.e-5
        estimate = [(var(v+d*a)-var(v-d*a))/(4.*d*var(v)) for a in np.eye(20)]
        np.testing.assert_allclose(estimate,c,rtol=0.,atol=1.e-8)
        assert c@v==pytest.approx(1.) and w.sum()==pytest.approx(1.)
        np.testing.assert_allclose(module.size(r[:,::-1]*2.,s)[0][::-1],w)


def test_no_inactive_side_or_missing_observation():
    for a,b in [([[1.,1.]],0),([[0.,np.nan]],1),([],1)]:
        with pytest.raises(ValueError):
            module.size(a,b)

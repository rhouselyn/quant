from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import convex_readout as m


def fixture():
    rng = np.random.default_rng(332)
    raw = rng.normal(size=(37,50,129))
    raw[:,:40,-1],raw[:,40:,-1] = 1.,-1.
    y = np.where(raw[:,0,4]>0.,1.,-1.)
    return raw,y,rng.uniform(.2,1.,len(raw))


def test_weighted_multicollinear_and_coordinate_independence():
    raw,t,w = fixture()
    x = m.means(raw)
    x[:,:,3] = x[:,:,4]
    original = m.fit(x,t,w)
    assert max(m.rotation_check(x,t,w,original).values())<1.e-8
    duplicate = m.fit(np.repeat(x,2,axis=0),np.repeat(t,2),np.repeat(w/2.,2))
    for k in m.ARMS:
        np.testing.assert_allclose(m.predict(original,k,x),m.predict(duplicate,k,x),atol=1.e-8,rtol=0.)


def test_objective_derivatives():
    x,y,w = fixture()
    a = np.column_stack([np.ones(len(y)),x[:,0,:7]])
    v = np.arange(8)/7.
    g,H = m.gradient(a,y,w,v)
    assert np.linalg.eigvalsh(H).min()>0.
    for i,d in enumerate(np.eye(8)*1.e-5):
        diff = (m.objective(a,y,w,v+d)-m.objective(a,y,w,v-d))/2.e-5
        assert abs(diff-g[i])<1.e-7
        diff2 = (m.gradient(a,y,w,v+d)[0]-m.gradient(a,y,w,v-d)[0])/2.e-5
        np.testing.assert_allclose(diff2,H[i],atol=1.e-7,rtol=0.)


def test_explanations_do_not_use_other_dates():
    raw,t,w = fixture()
    model = m.fit(m.means(raw),t,w)
    for k in m.ARMS:
        margin,contrib = m.explain(model,k,raw)
        flip = np.r_[np.arange(40)[::-1],np.arange(40,50)[::-1]]
        other,parts = m.explain(model,k,raw[:10,flip])
        np.testing.assert_allclose(other,margin[:10],atol=1.e-12,rtol=0.)
        np.testing.assert_allclose(parts,contrib[:10,flip],atol=1.e-12,rtol=0.)
    for bad in (np.ones_like(t),t*2):
        with pytest.raises(ValueError):
            m.fit(m.means(raw),bad,w)
    with pytest.raises(ValueError):
        m.fit(m.means(raw),t,-w)
    with pytest.raises(ValueError):
        m.means(raw[:,::-1])

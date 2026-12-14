from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import run_input_proxy as app


def test_same_weights_do_not_depend_on_order_or_overlap():
    z = np.random.default_rng(11).normal(size=(3,580,128))
    a,b = (np.arange(20),None),(np.arange(15,25),None)
    x = app.centers(z,a,b)
    y = app.centers(z,(a[0][::-1],np.ones(20)/20),(b[0][::-1],np.ones(10)/10))
    np.testing.assert_allclose(x,y,rtol=0.,atol=1.e-14)
    np.testing.assert_array_equal(x[:,:,-1],np.tile([1.,-1.],(3,1)))
    with pytest.raises(ValueError):
        app.centers(z,(np.arange(20),np.ones(20)/30),b)
    with pytest.raises(ValueError):
        app.centers(z,(np.array([3,3]),None),b)
    with pytest.raises(ValueError):
        app.centers(z,(np.array([-1]),None),b)


def test_frozen_root_is_additive_between_legs():
    z = np.random.default_rng(8).normal(size=(3,580,128))
    a,b,u,v = [(np.arange(n,m),None) for n,m in [(0,40),(40,50),(24,44),(280,290)]]
    keys = {'ORIGINAL':(a,b),'LEGPAIR':(u,v),'LEGL':(u,b),'LEGS':(a,v)}
    cases = {k:app.centers(z,*pair)[None] for k,pair in keys.items()}
    out,err = app.forward(cases,app.c.slim.weights(app.c.KIT/'weights'))
    assert err<1.e-12
    np.testing.assert_allclose(out['ORIGINAL'][:,:,0],out['LEGS'][:,:,0],rtol=0.,atol=1.e-12)
    np.testing.assert_allclose(out['ORIGINAL'][:,:,1],out['LEGL'][:,:,1],rtol=0.,atol=1.e-12)
    direct = app.score(out['LEGPAIR'])
    expected = app.score(out['LEGL'])+app.score(out['LEGS'])-app.score(out['ORIGINAL'])
    np.testing.assert_allclose(direct,expected,rtol=0.,atol=1.e-12)

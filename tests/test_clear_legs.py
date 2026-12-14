from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import clear_weights as weights
import long_tail as parent


def example():
    rng = np.random.default_rng(123)
    data = rng.uniform(-1,1,size=(20,32,7))
    data[:,:,6] = 1.
    data[0,-1,6] = 0.
    data[1,:9,6] = 0.
    data[2,:8,6] = 0.
    rule = dict(unit=.005,coefficients=dict(zip(weights.TERMS,rng.normal(0,.001,size=36),strict=True)))
    names = [f'{s:02d}' for s in range(20)]
    return data,rule,names


def test_linear_score_can_be_audited_by_economic_category():
    x,rule,names = example()
    out = weights.step(names,x,rule,{})
    assert out['valid'].sum()==18
    assert not out['valid'][0] and not out['valid'][1] and out['valid'][2]
    np.testing.assert_allclose(out['proposal'][:2],.05)
    np.testing.assert_allclose(sum(out[k] for k in weights.FIELDS),out['score'],atol=1.e-16,rtol=0.)
    np.testing.assert_allclose(out['score'].sum(),0.,atol=1.e-16)
    before = out['weight']
    x[0:2,:,:6] = 1.
    np.testing.assert_allclose(weights.step(names,x,rule,{})['weight'],before)
    with pytest.raises(ValueError):
        weights.step(names[::-1],x,rule,{})
    x[1,0,-1] = np.nan
    with pytest.raises(ValueError):
        weights.step(names,x,rule,{})


def test_all_missing_and_memory_agree_with_original_hinge_projection():
    x,rule,names = example()
    prev = dict.fromkeys(names[:9],.05)
    for eligible in (True,False):
        if not eligible:
            x[:,:,6] = 0.
        q = weights.step(names,x,rule,prev)
        direct,_ = parent.project(q['proposal'],q['prior'])
        np.testing.assert_allclose(q['weight'],direct,atol=1.e-12,rtol=0.)
        np.testing.assert_allclose(q['weight'].sum(),1.,rtol=0.,atol=1.e-12)
        if not eligible:
            np.testing.assert_array_equal(q['score'],0.)
            np.testing.assert_allclose(q['weight'],.05,atol=1.e-12)


def test_reused_names_are_an_unscaled_memory():
    x,rule,names = example()
    first = weights.step(names,x,rule,{})
    prior = dict(zip(names[:7],first['weight'][:7],strict=True))
    second = weights.step(names,x,rule,prior)
    np.testing.assert_array_equal(second['prior'][7:],0.)
    np.testing.assert_array_equal(second['prior'][:7],first['weight'][:7])
    assert abs(second['weight'].sum()-1.)<1.e-12

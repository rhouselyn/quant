from pathlib import Path
import sys
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import root_plain as original
import root_slim as slim


def case(name):
    return original.project(slim.parse((ROOT/f'docs/evidence/20261214_root_kit/{name}.json').read_bytes()))


def test_slim_matches_previous_stateless_cases():
    models = slim.weights(ROOT/'outputs/root_kit_v1/a001/weights')
    prior = original.core.load_models()
    for name in ('first_validation','first_test','extra_vote'):
        x = case(name)
        expected = original.step(x,prior)
        new = slim.step(x,models)
        assert new['decision']['score']==pytest.approx(expected['decision']['score'],abs=1.e-12)
        assert new['decision']['main_long']==expected['decision']['choose_long']
        for k in slim.RULES:
            def positions(q):
                return {(r['symbol'],r['side']):r['weight'] for r in q['targets'][k]}
            assert positions(new)==pytest.approx(positions(expected),abs=1.e-12)
        assert len(new['decision']['omit'])==50


def test_slim_rejects_ineligible_data():
    x = case('extra_vote')
    for v in (dict(x,previous={}),dict(x,market=dict(x['market'],old_long=False)),
              dict(x,shock=dict(x['shock'],through='2030-01-01')),
              dict(x,features=dict(x['features'],symbols=['X']*50))):
        with pytest.raises(ValueError):
            slim.inspect(v)
    with pytest.raises(ValueError):
        slim.parse('{"a":2, "a":1}')


def test_stress_boundaries():
    random = np.random.default_rng(5)
    for _ in range(40):
        a,b = random.normal(.001,.025,(2,272))
        a[-20:] *= random.uniform(.3,4)
        b -= a
        trend = float(random.normal())
        q = slim.guards(a,b,trend)
        ref = original.scale(a,b,trend)
        assert q['protect']==pytest.approx(ref['protect'],abs=1.e-12)
        assert q['budget']==pytest.approx(ref['depth']['limit'],abs=1.e-12)
        assert q['loss']==pytest.approx(ref['depth']['observed'],abs=1.e-12)


def test_age_bounds_and_cash():
    x = case('first_test')
    x['shock']['sessions'].append('2021-01-09')
    with pytest.raises(ValueError):
        slim.inspect(x)
    cash = dict(version='plain/1',market=dict(date='2020-01-03',active=False),shock=None,features=None)
    assert all(v==[] for v in slim.step(cash,{})['targets'].values())

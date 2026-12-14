from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import repeated_loss as rule


def test_absence_of_repeated_losses_and_flat_series():
    for v in ([.2]+[0.]*19,[-.02]*20,[0.]*20):
        assert rule.stability(v)[1]==0
    assert rule.stability([.2]*20)[1]==pytest.approx(.2)
    with pytest.raises(ValueError):
        rule.stability([float('nan')]*20)


def test_extreme_day_cannot_alone_trigger_extra_hedge():
    main = [.01]*252+[0.]*19+[.18]
    for floor in (0.,.03,.25):
        q = rule.evaluate(main,[-x for x in main],floor,-.01)
        assert q['minimum']==0. and q['hedge']==floor and q['standard']==.25
    two = main.copy()
    two[-2] = .18
    assert rule.evaluate(two,[-x for x in two],.03,-.01)['hedge']==.25
    assert rule.evaluate(two,[-x for x in two],.03,.01)['hedge']==.03


def test_formula_matches_all_twenty_omissions():
    rng = np.random.default_rng(149)
    for _ in range(50):
        data = rng.normal(0,.01,20)
        measured = rule.stability(data)[1]
        observed = min(np.sqrt(np.mean(np.clip(np.delete(data,i),0,None)**2)) for i in range(20))
        assert abs(measured-observed)<1e-13
    with pytest.raises(ValueError):
        rule.evaluate([0.]*272,[0.]*271,0.,0.)
    with pytest.raises(ValueError):
        rule.evaluate([0.]*272,[0.]*272,.26,0.)

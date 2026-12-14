from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import risk_decision as policy
import exposure_control as model


@pytest.mark.parametrize('mode',policy.VALID)
def test_analytic_and_array_replays(mode):
    rng = np.random.default_rng(353)
    for n in range(26):
        a,b = rng.standard_normal((2,272))*.02
        a[-20:] += .01
        for signed in (.02,-.02):
            ref = model.proposal(a,b,signed,mode,n/100)
            p = policy.compute(a.tolist(),b.tolist(),n/100,signed,mode)
            np.testing.assert_allclose([p[k] for k in ('hedge','floor','observed','ceiling','after')],
                [ref[k] for k in ('hedge','floor','before','limit','actual')],atol=1.e-12,rtol=0)


def fixture(date,active=True):
    obs = policy.core.Observation(date,active,True,{str(i):.05 for i in range(20)},
            [str(i) for i in range(10)],[str(i) for i in range(4,14)],.5,-.02,
            {str(i):(.01,.02) for i in range(20)})
    a = [0.02]*252+[0.03]*20 if active else []
    return obs,dict(date=date,fingerprint=policy.fingerprint(obs),through=date,main=a,other=[-x for x in a])


def test_shadow_and_reset():
    items = [fixture('2021-01-01'),fixture('2021-01-08',False),fixture('2021-01-15')]
    out = list(policy.replay(*zip(*items)))
    assert len(out)==6 and out[0].facts['hedge']==.17 and out[1].facts['hedge']==pytest.approx(1./6)
    assert out[2].orders==out[3].orders=={}
    assert out[4].facts['turn']==pytest.approx(1.0)
    assert out[0].orders==out[-2].orders


def test_reject_future_or_wrong():
    a,v = fixture('2021-01-01')
    for r in [dict(v,through='2022-01-01'),dict(v,fingerprint='wrong'),dict(v,main=[0.]*271)]:
        with pytest.raises(ValueError):
            list(policy.replay([a],[r]))
    with pytest.raises(ValueError):
        list(policy.replay([a,a],[v,v]))

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import seed_permutations as cross


def test_permutation_identity_and_interaction():
    rng = np.random.default_rng(17)
    row = rng.normal(size=(20,3,1))
    col = rng.normal(size=(20,1,3))
    linear = row+col
    s = cross.split(linear)
    np.testing.assert_allclose(s.interaction,0.,atol=1.e-25)
    np.testing.assert_allclose(s.score,s[cross.KEYS[1]],atol=1.e-14)
    z = linear+np.eye(3)
    g = cross.split(z)
    np.testing.assert_allclose(g[cross.KEYS[0]],s.score+1)
    np.testing.assert_allclose(g.score,s.score+1/3)
    a = cross.components(g)
    assert sum(a['share'].values())==pytest.approx(1.)
    assert cross.split(np.zeros((1,3,3))).long_target.iloc[0]==0.
    assert cross.components(cross.split(np.zeros((1,3,3))))['share'] is None
    with pytest.raises(ValueError):
        cross.split(z[:,:2])


def test_pass_requires_four_same_keys():
    z = pd.DataFrame([dict(weeks=n,fee=f,pair=p,**{k:0. for k in cross.LIMITS})
                      for n in (153,255,295) for p in cross.KEYS for f in (10,30)])
    z['within'] = True
    assert cross.verdict(z)['stable']
    for n,j in [(153,1),(295,2)]:
        match = (z.pair==cross.KEYS[j])&(z.weeks==n)&(z.fee==30)
        z.loc[match,'week_saved_pp'] = -1.01
        z.loc[match,'within'] = False
        assert cross.verdict(z)['stable']==(j==1)

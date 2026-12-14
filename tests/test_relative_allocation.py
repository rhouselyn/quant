"""Independent scalar minimax check, leg-level turnover and causal prefixes."""
from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import relative_allocation as policy


@pytest.mark.parametrize('anchor',[0.,.5,1.])
def test_scalar_grid(anchor):
    rng = np.random.default_rng(19)
    grid = np.arange(101)/100.
    if anchor!=.5:
        grid = grid[np.abs(grid-anchor)<=.25]
    for _ in range(70):
        f,s = rng.normal(size=2)*.015
        risk = rng.uniform()*.01
        prev = rng.uniform()
        turn = 2*np.abs(grid-prev)
        j,values = policy.select(f,s,risk,anchor,grid,turn)
        def u(a,x):
            return a*x-.006*abs(x-prev)-2*risk*(x-anchor)**2
        best = [max(u(b,x) for x in grid) for b in [f,s]]
        costs = [max(v-u(b,x) for b,v in zip([f,s],best)) for x in grid]
        assert costs[j]==pytest.approx(min(costs),abs=1.e-12)
        assert values['regret']==pytest.approx(costs[j])
        assert values['regret']<=values['initial']+1.e-14


def test_no_direction_constraint():
    books = [{(1,'a'):1.,(-1,'a'):1.}]*4
    z = [[.2,.1,0.],[-.1,-.2,0.],[.1,-.1,0.],[.03,.02,0.]]
    seq = policy.walk(books,z)
    assert seq[0]['share']==1. and seq[1]['share']==0.
    assert seq[1]['turn']==2.
    assert seq[:2]==policy.walk(books[:2],z[:2])
    reverse = policy.walk(books,z,[False,True,False,False])
    assert reverse[0]['share']==.25 and reverse[1]['share']==.75
    cash = policy.walk([books[0],{},*books[2:]],z)
    assert cash[2]['turn']==pytest.approx(1.)


def test_no_preference_is_the_anchor():
    for anchor in (0.,.5,1.):
        k,terms = policy.select(0.,0.,0.,anchor,np.arange(101)/100.,np.ones(101))
        assert k==int(anchor*100) and terms['regret']==0.

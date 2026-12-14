from pathlib import Path
import sys
import numpy as np
import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import roster_stability as s


def test_deliberately_conflicting_votes_and_reset():
    q = np.array([.8,.2,.3,.85,.45,.6,.5])
    d = np.array([1,0,1,0,0,1,0])
    on = np.array([1,1,1,1,0,1,1],bool)
    out = s.allocation(q,d,on)
    np.testing.assert_allclose(out['MOVE'],[.8,.2,.3,.3,0,.6,.5])
    np.testing.assert_allclose(out['MAJ'],[1,0,0,1,0,1,0])
    np.testing.assert_allclose(out['LIMIT'],[.8,.2,.75,.25,0,.75,.25])
    np.testing.assert_allclose(out['SHARE'],q*on)
    for j in range(len(d)):
        prefix = s.allocation(q[:j+1],d[:j+1],on[:j+1])
        for key in s.ARMS:
            assert prefix[key][-1]==out[key][j]
    with pytest.raises(ValueError):
        s.allocation([1.1],[1])
    with pytest.raises(ValueError):
        s.allocation([0.],[.3])


def test_all_four_hundred_deletions_equal_brute_force():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    x = torch.randn(6,50,129)
    x[:,:40,-1] = 1
    x[:,40:,-1] = -1
    spec = dict(arm='RESID',objective='SQUARE',params={k:v.tolist() for k,v in
                s.Layer('RESID').state_dict().items()},center=[.1]*129,scale=[1.3]*129)
    z,v = s.enumerate_scores(spec,x)
    y,r = s.naive(spec,x)
    np.testing.assert_allclose(z,y,atol=1e-12,rtol=0)
    np.testing.assert_allclose(v,r,atol=1e-12,rtol=0)
    # Compare a sample against a literal 39/9 forward pass after stock deletion.
    net = s.network(spec)
    for i,j in [(0,0),(17,3),(39,9)]:
        picked = [k for k in range(50) if k not in (i,j+40)]
        h = net.proj(s.standardized(spec,x)[:,picked])
        pools = torch.stack((h[:,:39].mean(1),h[:,39:].mean(1)),1)
        np.testing.assert_allclose(net(pools,pooled=True).detach().numpy(),v[:,i,j],atol=1e-12,rtol=0)
    out = s.combine({i:(z,v) for i in (42,43,44)})
    np.testing.assert_allclose(out['support'],(v>0).mean((1,2)))
    np.testing.assert_array_equal(np.unpackbits(np.frombuffer(bytes.fromhex(out['outcomes'][1]),np.uint8)),
                                   v[1].ravel()>0)
    assert np.array_equal(np.fromstring(out['scores'][0],sep=',')>0,v[0].ravel()>0)
    with pytest.raises(ValueError):
        s.enumerate_scores(dict(spec,objective='PROB'),x)

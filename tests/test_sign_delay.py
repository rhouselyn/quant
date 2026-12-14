from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import run_sign_delay as policy


@pytest.mark.parametrize('half',[False,True])
def test_stable_memory_is_causal_and_cash_clears_it(half):
    a,s,w = [np.array(v,dtype=bool) for v in
             ([1,1,1,1,1,0,1,1],[1,0,1,1,1,0,0,1],[1,0,1,1,0,0,1,1])]
    up = np.arange(8)*.01+.80
    down = np.arange(8)*.005+.1
    prior,shift,result = policy.exposure(a,s,w,up,down,half)
    np.testing.assert_array_equal(prior,[-1,-1,0,0,0,-1,-1,-1])
    np.testing.assert_array_equal(shift,[0,0,1,1,0,0,0,0])
    want = np.where(s,up,down)
    want[2:4] = ((up+down)/2 if half else down)[2:4]
    want[5] = 0.
    np.testing.assert_allclose(result,want,rtol=0.,atol=1.e-12)


def test_deletion_recomputes_only_the_correct_leg():
    with torch.inference_mode():
        generator = torch.Generator().manual_seed(1781)
        net = policy.control.trainer.LegPool().double().eval()
        x = torch.randn(5,50,129,dtype=torch.float64,generator=generator)
        scores = policy.projected(net,x)
        torch.testing.assert_close(scores[:,0],net(x),rtol=0.,atol=1.e-12)
        for i in range(50):
            v = net.proj(x[:,torch.arange(50)!=i])
            n = 39 if i<40 else 40
            actual = net.readout(torch.stack([v[:,:n].mean(1),v[:,n:].mean(1)],1))
            torch.testing.assert_close(scores[:,i+1],actual,rtol=0.,atol=1.e-12)


def test_no_posthoc_increment_can_open_history():
    job = policy.trial.Trial({'C':'FLAT'},None)
    g = {x:False for x in policy.trial.GATES}
    g['increment'] = True
    assert job.choose({'C':dict(gates=g)})==[]
    g['compatible'] = True
    assert job.choose({'C':dict(gates=g)})==['C']

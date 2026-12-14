from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import canonical_training as c
import legacy_training_check as a


def test_permutation_obeys_year_active_slots_and_preserves_row_order():
    origins = np.r_[np.arange(8),np.repeat([0,1,2,3,4,5],2)]
    variant = np.r_[-np.ones(8,int),np.tile([0,2],2),np.tile([0,1],2),np.tile([0,2],2)]
    order = np.argsort(origins,kind='stable')
    groups,rows = c.structure(np.repeat([2011,2012],4),order,origins,variant)
    assert [x.tolist() for x in groups]==[[2,3],[0,1],[6,7],[4,5]]
    tests = [c.mapping(i,groups,rows) for i in range(25)]
    np.testing.assert_array_equal(tests[0],np.arange(len(origins)))
    assert len(np.unique(tests,axis=0))>2
    for t in tests:
        np.testing.assert_array_equal(variant[order][t],variant[order])
        np.testing.assert_array_equal(origins[order][t]//2,origins[order]//2)
        for idx in rows:
            ids = idx[idx>=0]
            assert len(np.unique(origins[order][t[ids]]))==1
    with pytest.raises(ValueError):
        c.mapping(-1,groups,rows)


def test_mask_divisor_must_match_resume_and_same_validation_loss(tmp_path):
    torch.set_num_threads(1)
    torch.manual_seed(125)
    x = torch.randn(12,50,129)
    y = torch.rand(12).round()
    mask = torch.tensor([1,3,5])
    data = x,y,torch.ones(12),x[:6],y[mask]
    args = dict(divisor=12,mask=mask)
    a.train(data,43,tmp_path/'part',6,**args)
    for wrong in [dict(divisor=11,mask=mask),dict(divisor=12,mask=mask-1)]:
        with pytest.raises(ValueError):
            a.train(data,43,tmp_path/'part',12,**wrong)
    whole = a.train(data,43,tmp_path/'whole',12,**args)
    part = a.train(data,43,tmp_path/'part',12,**args)
    assert whole['trace']==part['trace']
    for k,v in whole['model'].items():
        assert torch.equal(v,part['model'][k])
    assert whole['trace'][-1][1]==torch.nn.functional.binary_cross_entropy_with_logits(
        torch.tensor(a.predict(part,x[:6])[-1])[mask],y[mask]).item()

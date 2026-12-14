from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import legacy_training_check as a


def test_history_mapping_and_augmented_rows():
    years = np.repeat(range(2014,2018),10)
    enabled = np.arange(40)%2==0
    origins = np.repeat(np.flatnonzero(enabled),3)
    variants = np.tile(np.arange(3),20)
    groups,rows = a.bundles(years,enabled,origins,variants)
    np.testing.assert_array_equal(a.mapping(0,groups,rows),np.arange(100))
    o = a.mapping(1,groups,rows)
    assert not np.array_equal(o,np.arange(len(o)))
    np.testing.assert_array_equal(years[o[:40]],years)
    np.testing.assert_array_equal(enabled[o[:40]],enabled)
    np.testing.assert_array_equal(origins[o[40:]-40],o[origins])
    np.testing.assert_array_equal(variants[o[40:]-40],variants)
    with pytest.raises(AssertionError):
        a.bundles(years,enabled,origins,variants[::-1])


def test_counterfactual_pairs_and_initialization():
    specs = a.specs()
    assert len(set(specs))==len(specs)==278
    assert len({a.seed_for(i,s) for i in range(40) for s in (42,43,44)})==120
    assert a.seed_for(0,44)==44 and a.seed_for(39,43)==120118
    for i in range(1,40):
        assert ('fresh',0,i) in specs and ('paired',i,i) in specs and ('shuffled',i,0) in specs


def test_recover_and_reject_mismatched_labels(tmp_path):
    torch.set_num_threads(2)
    assert a.resume_check(tmp_path)
    x,y = torch.zeros(16,50,129),torch.ones(16)
    with pytest.raises(ValueError):
        a.train((x,y,y,x[:5],y[:5]),42,tmp_path/'broken.pt',13)


def test_pooling_order_matches_frozen_projection():
    torch.manual_seed(31)
    m = a.LegPool()
    x = torch.randn(7,50,129)
    with torch.no_grad():
        z = m.proj(x)
        pooled = torch.stack((z[:,:40].mean(1),z[:,40:].mean(1)),dim=1)
        assert torch.equal(m(x),m.readout(pooled))

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import run_multiview_bridge as pipeline
from quant_mvp.multiview_bridge import MultiViewBridge


def test_state_side_channel_matches_official_masked_instance_statistics():
    from chronos.chronos_bolt import InstanceNorm
    rng=np.random.default_rng(2)
    x=rng.uniform(10,30,size=(3,256,6)).astype(np.float32)
    x[0,:,0]=5.
    mask=np.ones((3,256),bool);mask[1,:31]=False;mask[2,-4:]=False
    features,loc,scale=pipeline.state_features(x,mask)
    _,(official_loc,official_scale)=InstanceNorm(use_arcsinh=True)(torch.from_numpy(np.where(mask[:,None,:],x.transpose(0,2,1),np.nan)))
    np.testing.assert_allclose(loc,official_loc.squeeze(-1),atol=1e-4,rtol=1e-5)
    np.testing.assert_allclose(scale,official_scale.squeeze(-1),atol=1e-4,rtol=1e-5)
    assert features.shape==(3,30) and np.isfinite(features).all()
    x2=x.copy();x2[1,:31,4:]=999
    _,other_loc,other_scale=pipeline.state_features(x2,mask)
    np.testing.assert_array_equal(loc,other_loc);np.testing.assert_array_equal(scale,other_scale)


def test_residual_validation_can_select_exact_step_zero(tmp_path):
    torch.manual_seed(3);model=MultiViewBridge(use_embeddings=False,residual=True,dropout=0.)
    initial={k:v.clone() for k,v in model.state_dict().items()}
    x=torch.zeros(4,50,30);base=torch.full((4,),.1)
    fetch=lambda l,r:(None,None,x[l:r],base[l:r])
    opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=.01)
    cp=pipeline.fit_batches(model,opt,fetch,np.full(4,-1.),np.full(4,473/4),fetch,np.ones(4),
        dict(test='step-zero'),tmp_path/'state.pt','BASE_STATE',3,'cpu',steps=3,microbatch=4)
    assert cp['completed_steps']==3 and len(cp['trace'])==3 and cp['selected']==0
    assert cp['initial_val_bce']==cp['best']
    for key,value in cp['best_state'].items():torch.testing.assert_close(value,initial[key],atol=0,rtol=0)
    assert not torch.equal(cp['state']['readout.3.bias'],initial['readout.3.bias'])


def test_continuous_and_resumed_updates_match_with_dropout(tmp_path):
    torch.manual_seed(5);x=torch.randn(9,50,30);target=np.arange(9)%2;weights=np.full(9,473/9)
    fetch=lambda l,r:(None,None,x[l:r],None)
    def fit(name,stop=None):
        torch.manual_seed(7);m=MultiViewBridge(use_embeddings=False,dropout=.1)
        opt=torch.optim.AdamW(m.parameters(),lr=3e-4,weight_decay=.01)
        return pipeline.fit_batches(m,opt,fetch,target,weights,fetch,target,dict(test='resume'),
            tmp_path/(name+'.pt'),'STATE',7,'cpu',steps=4,microbatch=3,stop_after=stop)
    continuous=fit('continuous');fit('resumed',2);resumed=fit('resumed')
    assert continuous['trace']==resumed['trace'] and continuous['selected']==resumed['selected']
    for key,value in continuous['state'].items():torch.testing.assert_close(value,resumed['state'][key],atol=0,rtol=0)

"""Compare original and bridge P6, then exercise all first-stage variants on CUDA."""
import subprocess
import sys
from pathlib import Path

import torch

import run_dyt_cs as w


CODE = r'''
import json,sys,torch,yaml,numpy as np
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from quant_mvp.financial_return import build_model,date_mean_nll,within_group_pair_loss
from quant_mvp.overnight_variants import build_optimizer
torch.set_num_threads(4);torch.manual_seed(42)
run=Path(sys.argv[2]);cfg=yaml.safe_load((run/'config.yaml').read_text(encoding='utf8'))
pre=json.loads((run/'preprocessing.json').read_text(encoding='utf8'))
if sys.argv[4]=='bridge':cfg['model_type']='financial_return_v2_cs'
model=build_model(cfg,np.array(pre['industry_ids']),pre).eval()
initial={k:v.detach().clone() for k,v in model.state_dict().items()}
x=torch.randn(1,580,40,30);m=torch.randn(1,6);mask=torch.ones(1,580,dtype=torch.bool)
y=torch.randn(1,580)*.03
out=model(x,None,m,mask)
torch.manual_seed(17)
loss=date_mean_nll(out,y,mask,cfg['distribution_family'],mean_s_ref=model.s_ref)
loss=loss+.1*within_group_pair_loss(out,y,mask,model.s_ref)
opt=build_optimizer(model,[dict(params=list(model.parameters()))],cfg)
loss.backward();grads={k:None if p.grad is None else p.grad.clone() for k,p in model.named_parameters()}
opt.step()
torch.save(dict(initial=initial,output=out,loss=loss.detach(),grads=grads,updated=model.state_dict()),sys.argv[3])
'''


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    elif a is None:
        assert b is None
    else:
        torch.testing.assert_close(a,b,rtol=0,atol=0,equal_nan=True)


def main():
    out=w.OUT
    parent=w.ROOT/'outputs/p6_muon_seeds_v1/seed42/runs/research_P6_MUON_SQRELU_F0_s42_a1'
    results=[]
    for label,source in [('old',w.ROOT/'outputs/optimizer_activation_v1/frozen_source'),('bridge',w.SOURCE)]:
        target=out/f'parity_{label}.pt'
        subprocess.run([sys.executable,'-c',CODE,str(source/'src'),str(parent),str(target),label],check=True,cwd=w.ROOT)
        results.append(torch.load(target,map_location='cpu',weights_only=True))
    compare(*results)
    sys.path.insert(0,str(w.SOURCE/'src'))
    from quant_mvp.financial_return import build_model,date_mean_nll
    from quant_mvp.cross_section import DynamicTanh
    import yaml,numpy as np
    cfg=yaml.safe_load((parent/'config.yaml').read_text(encoding='utf8'))
    pre=w.q.read(parent/'preprocessing.json')
    torch.set_num_threads(4)
    counts={}
    for arm in w.ARMS[1:]:
        config=yaml.safe_load((out/f'configs/{arm}_s42.yaml').read_text(encoding='utf8'))
        model=build_model(config,np.array(pre['industry_ids']),pre).cuda().train()
        x=torch.randn(2,580,40,30,device='cuda')
        m=torch.randn(2,6,device='cuda');mask=torch.ones(2,580,device='cuda',dtype=torch.bool)
        y=torch.randn(2,580,device='cuda')*.03
        pred=model(x,None,m,mask)
        loss=date_mean_nll(pred,y,mask,'normal_log',mean_s_ref=model.s_ref)
        loss.backward()
        assert torch.isfinite(loss)
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        count=sum(isinstance(m,DynamicTanh) for m in model.modules())
        assert count==(11 if arm=='DYT_LN' else 0)
        counts[arm]=dict(parameters=sum(p.numel() for p in model.parameters()),dyt=count,loss=float(loss.detach()))
        del model,pred,loss
        torch.cuda.empty_cache()
    w.q.write(out/'preflight.json',dict(status='pass',bridge='exact parameters/outputs/loss/gradients/one HybridMuon update',
        device='cuda',variants=counts,checks_sha256=w.q.sha(Path(__file__))))
    print('exact P6 bridge and all four CUDA variants passed')


if __name__=='__main__':
    main()

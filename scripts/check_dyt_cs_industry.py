"""Exact deterministic CPU G0 bridge plus full-universe CUDA gate for G05/G1."""
import subprocess
import sys
from pathlib import Path

import torch

import run_dyt_cs_industry as w


CODE = r'''
import json,sys,torch,yaml,numpy as np
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from quant_mvp.financial_return import build_model,date_mean_nll,within_group_pair_loss
from quant_mvp.overnight_variants import build_optimizer
torch.set_num_threads(4);torch.manual_seed(42)
run=Path(sys.argv[2]);cfg=yaml.safe_load((run/'config.yaml').read_text(encoding='utf8'))
pre=json.loads((run/'preprocessing.json').read_text(encoding='utf8'))
model=build_model(cfg,np.array(pre['industry_ids']),pre).cpu().eval()
initial={k:v.detach().clone() for k,v in model.state_dict().items()}
x=torch.randn(1,580,40,30,device='cpu');m=torch.randn(1,6,device='cpu')
mask=torch.ones(1,580,dtype=torch.bool,device='cpu');y=torch.randn(1,580,device='cpu')*.03
out=model(x,None,m,mask);shared={k:v for k,v in out.items() if not k.startswith('cs_')}
torch.manual_seed(17)
loss=date_mean_nll(out,y,mask,cfg['distribution_family'],mean_s_ref=model.s_ref)
loss=loss+.1*within_group_pair_loss(out,y,mask,model.s_ref)
opt=build_optimizer(model,[dict(params=list(model.parameters()))],cfg)
loss.backward();grads={k:None if p.grad is None else p.grad.clone() for k,p in model.named_parameters()}
opt.step()
torch.save(dict(initial=initial,output=shared,loss=loss.detach(),grads=grads,updated=model.state_dict()),sys.argv[3])
'''


def compare(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            compare(a[key], b[key])
    elif a is None:
        assert b is None
    else:
        torch.testing.assert_close(a, b, rtol=0, atol=0, equal_nan=True)


def main():
    w.bind()
    parent = w.PARENT/'runs/research_ENTMAX15_F0_s42_a1'
    results = []
    for label, source in [('old', w.PARENT/'frozen_source'), ('new', w.SOURCE)]:
        target = w.OUT/f'parity_g0_{label}.pt'
        subprocess.run([sys.executable, '-c', CODE, str(source/'src'), str(parent), str(target)],
                       check=True, cwd=w.ROOT)
        results.append(torch.load(target, map_location='cpu', weights_only=True))
    compare(*results)

    sys.path.insert(0, str(w.SOURCE/'src'))
    from quant_mvp.financial_return import build_model, date_mean_nll, within_group_pair_loss
    import numpy as np
    import yaml

    pre = w.q.read(parent/'preprocessing.json')
    counts = {}
    for arm in w.NEW_ARMS:
        cfg = yaml.safe_load((w.OUT/f'configs/{arm}_s42.yaml').read_text(encoding='utf8'))
        model = build_model(cfg, np.array(pre['industry_ids']), pre).cuda().train()
        x = torch.randn(2, 580, 40, 30, device='cuda')
        market = torch.randn(2, 6, device='cuda')
        mask = torch.ones(2, 580, device='cuda', dtype=torch.bool)
        target = torch.randn(2, 580, device='cuda') * .03
        output = model(x, None, market, mask)
        loss = date_mean_nll(output, target, mask, 'normal_log', mean_s_ref=model.s_ref)
        loss = loss + .1 * within_group_pair_loss(output, target, mask, model.s_ref)
        loss.backward()
        assert torch.isfinite(loss)
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        torch.testing.assert_close(output['market_log']+output['industry_log']+output['alpha_log'],
                                   output['mu_log'])
        assert torch.isfinite(output['cs_within_log'][mask]).all()
        assert torch.isfinite(output['cs_industry_log'][mask]).all()
        assert model.cs_industry_gain == w.GAINS[arm]
        counts[arm] = dict(parameters=sum(p.numel() for p in model.parameters()),
                           industry_gain=model.cs_industry_gain, loss=float(loss.detach()))
        del model, output, loss
        torch.cuda.empty_cache()
    assert len({row['parameters'] for row in counts.values()}) == 1
    w.q.write(w.OUT/'preflight.json', dict(status='pass', device='cuda',
        bridge='G0 exact CPU shared parameters/outputs/loss/gradients/one HybridMuon update',
        variants=counts, checks_sha256=w.q.sha(Path(__file__))))
    print('exact G0 bridge and both full-universe CUDA variants passed')


if __name__ == '__main__':
    main()

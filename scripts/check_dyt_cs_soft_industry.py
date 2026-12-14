"""Mean-pool bridge and full-universe CUDA gate for bounded industry pooling."""
import subprocess
import sys
from pathlib import Path

import torch

import run_dyt_cs_soft_industry as w


CODE = r'''
import json,sys,torch,yaml,numpy as np
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from quant_mvp.financial_return import build_model,date_mean_nll,within_group_pair_loss
from quant_mvp.overnight_variants import build_optimizer
torch.set_num_threads(4);torch.manual_seed(42)
run=Path(sys.argv[2]);cfg=yaml.safe_load((run/'config.yaml').read_text(encoding='utf8'))
pre=json.loads((run/'preprocessing.json').read_text(encoding='utf8'))
model=build_model(cfg,np.array(pre['industry_ids']),pre).cuda().eval()
initial={k:v.detach().clone() for k,v in model.state_dict().items()}
x=torch.randn(1,580,40,30,device='cuda');m=torch.randn(1,6,device='cuda')
mask=torch.ones(1,580,dtype=torch.bool,device='cuda');y=torch.randn(1,580,device='cuda')*.03
out=model(x,None,m,mask);shared={k:v for k,v in out.items() if k!='industry_pool_weight'}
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


def bridge(arm, seed=42):
    specs = w.q.read(w.OUT/'control_specs.json')
    spec = next(s for s in specs if s['arm'] == arm and s['seed'] == seed)
    run = Path(spec['run'])
    results = []
    for label, source in [('old', w.PARENT/'frozen_source'), ('new', w.SOURCE)]:
        target = w.OUT/f'parity_{arm}_{label}.pt'
        subprocess.run([sys.executable, '-c', CODE, str(source/'src'), str(run), str(target)],
                       check=True, cwd=w.ROOT)
        results.append(torch.load(target, map_location='cpu', weights_only=True))
    compare(*results)


def main():
    w.bind()
    bridge('ENTMAX15')
    bridge('ENTMAX15_G1')

    sys.path.insert(0, str(w.SOURCE/'src'))
    from quant_mvp.financial_return import build_model, date_mean_nll, within_group_pair_loss
    from quant_mvp.overnight_variants import build_optimizer
    import numpy as np
    import yaml

    parent = w.ROOT/'outputs/p6_muon_seeds_v1/seed42/runs/research_P6_MUON_SQRELU_F0_s42_a1'
    pre = w.q.read(parent/'preprocessing.json')
    counts = {}
    torch.set_num_threads(4)
    for arm in w.NEW_ARMS:
        cfg = yaml.safe_load((w.OUT/f'configs/{arm}_s42.yaml').read_text(encoding='utf8'))
        model = build_model(cfg, np.array(pre['industry_ids']), pre).cuda().train()
        assert model.industry_pool_score.weight.count_nonzero() == 0
        x = torch.randn(2, 580, 40, 30, device='cuda')
        market = torch.randn(2, 6, device='cuda')
        mask = torch.ones(2, 580, device='cuda', dtype=torch.bool)
        target = torch.randn(2, 580, device='cuda') * .03
        output = model(x, None, market, mask)
        weight = output['industry_pool_weight']
        for t in range(len(weight)):
            for group in output['effective_group'][t].unique():
                selected = weight[t, output['effective_group'][t].eq(group)]
                torch.testing.assert_close(selected.sum(), selected.new_tensor(1.), atol=2e-6, rtol=0)
                assert selected.max() / selected.min() <= torch.exp(selected.new_tensor(2.)) + 2e-5

        groups = [dict(params=list(model.parameters()))]
        optimizer = build_optimizer(model, groups, cfg)
        assert id(model.industry_pool_score.weight) not in optimizer.muon_ids
        scorer_gradients = []
        losses = []
        for _ in range(2):
            optimizer.zero_grad(set_to_none=True)
            output = model(x, None, market, mask)
            loss = date_mean_nll(output, target, mask, 'normal_log', mean_s_ref=model.s_ref)
            loss = loss + .1 * within_group_pair_loss(output, target, mask, model.s_ref)
            loss.backward()
            gradient = model.industry_pool_score.weight.grad
            scorer_gradients.append(0. if gradient is None else float(gradient.abs().sum()))
            assert torch.isfinite(loss)
            assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
            losses.append(float(loss.detach()))
            optimizer.step()
        assert scorer_gradients[0] == 0 and scorer_gradients[1] > 0
        assert model.industry_pool_score.weight.count_nonzero() > 0
        torch.testing.assert_close(output['market_log']+output['industry_log']+output['alpha_log'],
                                   output['mu_log'])
        counts[arm] = dict(parameters=sum(p.numel() for p in model.parameters()),
                           added_parameters=model.industry_pool_score.weight.numel(),
                           industry_gain=model.cs_industry_gain, losses=losses,
                           scorer_gradient_l1=scorer_gradients)
        del model, output, loss, optimizer
        torch.cuda.empty_cache()
    assert len({row['parameters'] for row in counts.values()}) == 1
    assert all(row['added_parameters'] == 128 for row in counts.values())
    w.q.write(w.OUT/'preflight.json', dict(status='pass', device='cuda',
        bridge='G0/G1 mean pools exact on shared state/output/loss/gradients/one HybridMuon update',
        pooling='bounded tanh attention; zero-init mean; scorer gets fallback AdamW gradient on step 2',
        variants=counts, checks_sha256=w.q.sha(Path(__file__))))
    print('exact mean bridges and both bounded-pool full-universe CUDA variants passed')


if __name__ == '__main__':
    main()

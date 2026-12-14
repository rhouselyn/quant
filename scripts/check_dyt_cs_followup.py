"""Full-universe CUDA gate for the queued DyT/CS follow-up."""
import sys

import numpy as np
import torch
import yaml

import run_dyt_cs_followup as w


def main():
    w.bind()
    sys.path.insert(0, str(w.SOURCE/'src'))
    from quant_mvp.cross_section import DynamicTanh
    from quant_mvp.financial_return import build_model, date_mean_nll, within_group_pair_loss

    parent = w.ROOT/'outputs/p6_muon_seeds_v1/seed42/runs/research_P6_MUON_SQRELU_F0_s42_a1'
    pre = w.q.read(parent/'preprocessing.json')
    counts = {}
    torch.set_num_threads(4)
    for arm in w.NEW_ARMS:
        cfg = yaml.safe_load((w.OUT/f'configs/{arm}_s42.yaml').read_text(encoding='utf8'))
        model = build_model(cfg, np.array(pre['industry_ids']), pre).cuda().train()
        x = torch.randn(2, 580, 40, 30, device='cuda')
        market = torch.randn(2, 6, device='cuda')
        mask = torch.ones(2, 580, device='cuda', dtype=torch.bool)
        target = torch.randn(2, 580, device='cuda') * .03
        prediction = model(x, None, market, mask)
        loss = date_mean_nll(prediction, target, mask, 'normal_log', mean_s_ref=model.s_ref)
        loss = loss + .1 * within_group_pair_loss(prediction, target, mask, model.s_ref)
        loss.backward()
        assert torch.isfinite(loss)
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        dyt = sum(isinstance(module, DynamicTanh) for module in model.modules())
        expected_dyt = 11 if cfg.get('stock_norm_variant', 'layernorm') == 'dyt_ln' else 0
        assert dyt == expected_dyt
        head = model.cs_refiner.head
        assert head.out_features == (2 if arm.endswith('SIGNMAG') else 1)
        counts[arm] = dict(parameters=sum(p.numel() for p in model.parameters()),
                           dyt=dyt, head_outputs=head.out_features, loss=float(loss.detach()))
        del model, prediction, loss
        torch.cuda.empty_cache()
    w.q.write(w.OUT/'preflight.json', dict(status='pass', device='cuda', variants=counts,
        inherited_bridge=w.q.sha(w.PARENT/'preflight.json'), checks_sha256=w.q.sha(__file__)))
    print('all four full-universe CUDA variants passed')


if __name__ == '__main__':
    main()

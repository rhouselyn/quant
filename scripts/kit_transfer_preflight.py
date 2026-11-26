"""Prove the packed daily inputs reach the standard model at real batch size."""
import json
from pathlib import Path
import sys

import numpy as np
import torch
import yaml

from run_weekly_architecture import arrays, build_model
from quant_mvp.hierarchy_engine import make_batch


def preflight(base_path, output, config_paths):
    base = yaml.safe_load(Path(base_path).read_text(encoding='utf-8'))
    torch.set_num_threads(4)
    torch.manual_seed(base['seed'])
    shared = arrays(base)
    reference = build_model(base,shared[8],shared[9]).eval()
    dates = np.arange(320, 336)
    device = torch.device('cuda')
    reference = reference.to(device)
    with torch.no_grad():
        expected = reference(*make_batch(shared,dates,base,device))[2]
    results, daily_mask = [], None
    for config in config_paths:
        cfg = yaml.safe_load(Path(config).read_text(encoding='utf-8'))
        data = arrays(cfg)
        np.testing.assert_array_equal(data[4],shared[4])
        np.testing.assert_array_equal(data[2],shared[2])
        mask = data[10][..., 5::6]
        assert np.isin(mask, (0,1)).all() and mask.mean() > .5
        if 'KITDAILY' in config:
            daily_mask = mask.copy()
        if 'KITCANDLE' in config:
            np.testing.assert_array_equal(daily_mask,mask)
        torch.manual_seed(base['seed'])
        model = build_model(cfg,data[8],data[9]).to(device).eval()
        batch = make_batch(data,dates,cfg,device)
        assert batch[1].shape == (16,580,8,30)
        with torch.no_grad():
            torch.testing.assert_close(model(*batch)[2],expected,atol=0,rtol=0)
        model.train()
        torch.cuda.reset_peak_memory_stats()
        scores = model(*batch)[2]
        (scores.square().mean()).backward()
        grad = model.daily_gate.grad
        assert torch.isfinite(scores).all() and torch.isfinite(grad).all() and torch.count_nonzero(grad)
        results.append(dict(arm=Path(config).stem, parameters=sum(p.numel() for p in model.parameters()),
                            daily_backend=model.daily_encoder.backend,
                            peak_mib=torch.cuda.max_memory_allocated()/2**20))
        del model, data, batch, scores, grad, mask
    assert len({r['parameters'] for r in results}) == 1
    Path(output).write_text(json.dumps({'pass':True,'cases':results}, indent=2))
    print(results)


if __name__ == '__main__':
    preflight(sys.argv[1],sys.argv[2],sys.argv[3:])

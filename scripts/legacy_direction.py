"""Reconstruct the three original fixed_5 heads from 40/10 pretrade tensors."""
import numpy as np
import pandas as pd

import hybrid_portfolio as book
from hybrid_persistent import O,ROOT,read,sha

VALID = O/'direction_head_v1/a001'
STOCK = O/'bce_old_roster_vectors_v1'
MATURITY = O/'gaussian_direction_v1/a001'
IDENTITY = ROOT/'docs/evidence/20261123_combination_baseline/manifest.json'
MEMBERS = (42,43,44)


def checkpoint(seed):
    return O/'bce_resample_low_grid_v1'/f'fixed_5_{seed}.pt'


def inputs():
    manifest = read(IDENTITY)
    paths = {r['seed']:ROOT/r['head'] for r in manifest['bce_members']}
    assert paths=={s:checkpoint(s) for s in MEMBERS}
    out = book.locked(VALID/'manifest.json',*paths.values())
    out += book.locked(MATURITY/'manifest.json',STOCK/'dates.json',
                       *(STOCK/f'old_s{s}_data.npz' for s in MEMBERS),
                       *(VALID/f'val_{s}.pt' for s in MEMBERS))
    assert all(sha(VALID/f'val_{s}.pt')==read(VALID/'ready.json')['arrays'][str(s)] for s in MEMBERS)
    return out+[IDENTITY,VALID/'ready.json']


def vectors(phase,days,seed):
    import torch
    assert phase in ('validation','test')
    dates = pd.DatetimeIndex(read(STOCK/'dates.json')[phase])
    assert dates.is_unique and dates.is_monotonic_increasing
    with np.load(STOCK/f'old_s{seed}_data.npz',allow_pickle=False) as data:
        if phase=='validation':
            x = torch.load(VALID/f'val_{seed}.pt',weights_only=True,map_location='cpu')
            positions = days.get_indexer(dates)
            assert len(positions)==123 and positions.min()>=0 and len(x)==len(days)==140
            np.testing.assert_array_equal(x.numpy()[positions],data['vx'])
        else:
            assert len(dates)==295 and dates.equals(days)
            x = torch.from_numpy(data['hx'])
    assert x.shape==(len(days),50,129) and torch.isfinite(x).all()
    return x


def forward(x,seed):
    import torch
    from torch.nn import functional as fn
    model = torch.load(checkpoint(seed),weights_only=True,map_location='cpu')
    state = model['state']
    def dense(x,key):
        return fn.linear(x,state[key+'.weight'],state[key+'.bias'])
    def norm(x,key):
        return fn.layer_norm(x,(32,),state[key+'.weight'],state[key+'.bias'])
    with torch.inference_mode():
        z = dense((x-model['mu'])/model['sd'],'proj')
        legs = torch.stack([z[:,:40].mean(1),z[:,40:].mean(1)],dim=1)
        q = norm(legs,'norm')
        h = q+dense(fn.gelu(dense(q,'ffn.0')),'ffn.2')
        result = dense(norm(h,'final_norm').flatten(1),'output').flatten()
    assert torch.isfinite(result).all()
    return result.numpy()


def signals(phase,active):
    import torch
    torch.set_num_threads(4)
    days = active.index[active]
    values = np.column_stack([forward(vectors(phase,days,s),s) for s in MEMBERS])
    x = pd.DataFrame(values,index=days,columns=[f'z{i}' for i in MEMBERS])
    legacy = book.legacy(active.index,phase)
    assert legacy.notna().equals(active)
    x['average'] = values.mean(1)
    x['reference'] = legacy.loc[days]
    x['long'] = x.average.gt(0.)
    x['split'] = ((values>0.).sum(1)%3)!=0
    x['vote'] = (values>0.).sum(1)>=2
    assert x.long.equals(x.reference.gt(0.))
    np.testing.assert_allclose(x.average,x.reference,rtol=1.e-5,atol=1.e-5)
    return x

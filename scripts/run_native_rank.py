"""Fit only the stock parameters of the same decision model on pre-2018 observations."""
import sys
from pathlib import Path

import numpy as np
import torch

import native_core as core
import native_jobs as run
from native_jobs import O,OUT,ROOT,save,read,sha

N = run.stage_root('native_panel')
PROTOCOL = ROOT/'docs/research_20261214_native_rank_protocol.md'
CONFIG = dict(epochs=10,dates=16,lr=.001,wd=.01,width=64,weeks=40)
DEVICE = 'cuda'


def data(device):
    pool = core.Pool(N/'inputs.npz',device)
    with np.load(N/'pretrain.npz') as f:
        idx,ret,valid = [torch.tensor(f[k],device=device) for k in ('rows','target','use')]
    assert idx.min()>=79 and (idx[1:]>idx[:-1]).all()
    assert np.all(pool.dates[idx.cpu().numpy()]<np.datetime64('2018-01-01'))
    assert len(idx)==776 and valid.sum()==216554 and valid.sum(1).min()>=100
    assert valid.dtype==torch.bool and torch.isfinite(ret[valid]).all()
    assert not (valid&~pool.eligible_long[idx]).any()
    return pool,idx,ret,valid


def model(device):
    net = core.Stocks().to(device)
    return net,torch.optim.AdamW(net.parameters(),lr=CONFIG['lr'],weight_decay=CONFIG['wd'],foreach=False)


def step(net,opt,batch,ids):
    pool,idx,y,mask = batch
    x = pool.window(idx[ids])
    _,score,rise = net(x)
    loss = core.stock_loss(score,rise,y[ids],mask[ids]).mean()
    norm = core.train_step(net,opt,loss)
    return torch.stack((loss.detach(),norm))


def preflight():
    core.deterministic(42,DEVICE)
    batch = data(DEVICE)
    def one(net,opt):
        ids = torch.randperm(len(batch[1]),device=DEVICE)[:CONFIG['dates']]
        out = step(net,opt,batch,ids)
        assert torch.isfinite(out).all() and out[1]>0
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
        return float(out[0])
    smoke = {}
    for seed in core.SEEDS:
        probe = lambda:core.restored_pair(lambda:model(DEVICE),one,DEVICE,seed,dict(seed=seed))
        result = probe()
        assert result==probe()
        smoke[seed] = result
    pool = batch[0]
    t = batch[1][:2]
    a = pool.window(t)
    assert torch.equal(a[0],pool.x[t[0]-39:t[0]+1].transpose(0,1))
    save(OUT/'ready.json',dict(config=CONFIG,gpu=torch.cuda.get_device_name(),seeds=smoke,
                               memory=torch.cuda.max_memory_allocated()))
    print('restoration and replay exact',smoke,flush=True)


def train(seed):
    assert read(OUT/'ready.json')['config']==CONFIG and seed in core.SEEDS
    core.deterministic(seed,DEVICE)
    batch = data(DEVICE)
    net,opt = model(DEVICE)
    state = OUT/f's{seed}/training_state.pt'
    meta = dict(seed=seed,config=CONFIG,manifest=sha(OUT/'manifest.json'))
    history = core.resume(state,net,opt,meta)
    n = len(batch[1])
    for i in range(len(history),CONFIG['epochs']):
        values = torch.zeros(2,device=DEVICE)
        order = torch.randperm(n,device=DEVICE)
        for ids in order.split(CONFIG['dates']):
            stats = step(net,opt,batch,ids)
            values += stats*(len(ids)/n)
        loss,norm = values.tolist()
        assert np.isfinite([loss,norm]).all() and norm>0
        history.append(dict(epoch=i+1,n=n,loss=loss,norm=norm))
        core.checkpoint(state,net,opt,meta,history)
        print('warm',seed,history[-1],flush=True)
    # The only trainable information passed on is this seed's own final stock state.
    core.atomic_save({k:v.cpu() for k,v in net.state_dict().items()},OUT/f's{seed}.pt')
    save(OUT/f's{seed}.json',dict(meta=meta,history=history,state=sha(state),weights=sha(OUT/f's{seed}.pt')))


def report():
    seeds = {}
    for seed in core.SEEDS:
        path = OUT/f's{seed}.pt'
        record = read(OUT/f's{seed}.json')
        state = OUT/f's{seed}/training_state.pt'
        assert sha(state)==record['state'] and sha(path)==record['weights']
        assert len(record['history'])==CONFIG['epochs']
        net = core.Stocks()
        net.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
        result = torch.load(state,weights_only=True,map_location='cpu')
        assert result['history']==record['history'] and result['meta']==record['meta']
        for k,v in net.state_dict().items():
            assert torch.isfinite(v).all() and torch.equal(v,result['model'][k])
        seeds[seed] = dict(loss=[v['loss'] for v in record['history']],weights=record['weights'])
    assert len({v['weights'] for v in seeds.values()})==len(core.SEEDS)
    save(OUT/'summary.json',dict(config=CONFIG,seeds=seeds,smoke=read(OUT/'ready.json'),
              observations=read(N/'summary.json')['training'],files=run.hashes(OUT)))
    print('accepted stock warmup',len(seeds),flush=True)


if __name__=='__main__':
    cmd = sys.argv[1]
    if cmd=='publish':
        files,need = run.upstream('native_panel',['inputs.npz','pretrain.npz'])
        stages = dict(preflight=['ready.json'])
        for s in core.SEEDS:
            stages[f'warm{s}'] = [f's{s}.pt',f's{s}.json',f's{s}/training_state.pt']
        gpu = list(stages)
        stages['report'] = ['summary.json']
        run.launch(Path(__file__),sys.argv[2],PROTOCOL,files+[ROOT/'tests/test_native_core.py'],
                    [Path(core.__file__)],stages,[need],gpu)
    elif cmd=='preflight':
        preflight()
    elif cmd=='report':
        report()
    else:
        assert cmd.startswith('warm')
        train(int(cmd[4:]))

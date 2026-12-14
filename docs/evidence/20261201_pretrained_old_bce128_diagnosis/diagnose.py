"""Read-only train/validation diagnostics; no fit, test scoring, or policy search."""
import json
import sys
from pathlib import Path

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / 'scripts'))
import resume_pretrained_old_bce128_frozen as pinned
job = pinned.job
np, pd, torch = job.np, job.pd, job.torch
from torch.nn import functional as F

OUT = ROOT / 'outputs/pretrained_old_bce128_diagnosis_v1'
PARENT = job.OUT
torch.set_num_threads(4)


def forward(model, pooled):
    if hasattr(model, 'adapter'):
        value = torch.cat((model.adapter(pooled[..., :-1]), pooled[..., -1:]), dim=-1)
        core = model.core
    else:
        value, core = pooled, model
    value = core.norm(core.proj(value))
    return core.output(core.final_norm(value+core.ffn(value)).flatten(1)).flatten()


def spectrum(value):
    value = value.reshape(-1, value.shape[-1]).astype(np.float64)
    value -= value.mean(0)
    gram = value @ value.T if value.shape[0] < value.shape[1] else value.T @ value
    eigen = np.maximum(np.linalg.eigvalsh(gram), 0)[::-1]
    total = eigen.sum()
    return dict(participation_rank=float(total**2/(eigen@eigen)),
        rank95=int(np.searchsorted(np.cumsum(eigen), .95*total)+1), top10_share=float(eigen[:10].sum()/total))


def effective_map(model):
    if hasattr(model, 'adapter'):
        return model.core.proj.weight[:, :128] @ model.adapter.weight
    return model.proj.weight[:, :128]


def gradients(model, x, target):
    loss = F.binary_cross_entropy_with_logits(forward(model, x), target)
    parameters = list(model.named_parameters())
    values = torch.autograd.grad(loss, [p for _, p in parameters])
    return float(loss), {k: v.detach().flatten() for (k, _), v in zip(parameters, values)}


def cos(a, b):
    return float(F.cosine_similarity(a, b, dim=0))


def main():
    job.immutable(OUT/'scope.json', dict(kind='read-only diagnostic', families=job.FAMILIES,
        seeds=[42,43,44], heads='fixed5 selected checkpoints only', input_phases=['train','validation'],
        no_training=True, no_test_predictions=True, no_threshold_search=True,
        source_sha256=job.sha(__file__), parent_complete=job.sha(PARENT/'complete.json')))
    r = job.rosters()
    keys = pd.MultiIndex.from_frame(pd.read_csv(PARENT/'window_keys.csv', parse_dates=['date']))
    indices = {phase:np.array([keys.get_indexer([(row.date,s) for s in (row.longs+'|'+row.shorts).split('|')])
                              for row in r.loc[r.phase.eq(phase)].itertuples()]) for phase in ('train','validation')}
    lock = job.read(PARENT/'validation_lock.json')
    reference = pd.read_csv(PARENT/'member_logits.csv', parse_dates=['date'])
    files = [Path(__file__), PARENT/'complete.json', PARENT/'validation_lock.json', PARENT/'member_logits.csv',
        PARENT/'window_keys.csv', PARENT/'training_loss.csv', PARENT/'quality.csv', job.PARENT/'common_baskets.csv',
        ROOT/'scripts/attention_followup.py', ROOT/'scripts/run_pretrained_longshort.py',
        PARENT/'source/src/quant_mvp/projected_leg_pool.py']
    output, gradients_rows, geometry, maps = [], [], [], []
    cache = {}
    for row in lock['selections']:
        if not row['arm'].endswith('_fixed5'):
            continue
        family, seed = row['family'], row['seed']
        path = Path(row['path']); assert job.sha(path) == row['sha256']; files.append(path)
        cp = torch.load(path, weights_only=True, map_location='cpu')
        datafile = job.PARENT/f'old_s{seed}_data.npz'; files.append(datafile)
        with np.load(datafile) as a:
            labels = {'train':torch.tensor(a['y'] > 0,dtype=torch.float32),
                      'validation':torch.tensor(a['vy'] > 0,dtype=torch.float32)}
            if family.startswith('old'):
                values = {}
                for phase, key in [('train','base'),('validation','vx')]:
                    x = (a[key]-cp['mu'].numpy())/cp['sd'].numpy()
                    values[phase] = torch.from_numpy(np.stack([x[:,:40].mean(1),x[:,40:].mean(1)],axis=1))
            else:
                if family not in cache:
                    folder = PARENT/'embeddings'/family
                    complete = job.read(folder/'complete.json')
                    assert job.sha(folder/'vectors.npy') == complete['vectors_sha256']
                    files += [folder/'vectors.npy',folder/'complete.json']
                    z = np.load(folder/'vectors.npy',mmap_mode='r')
                    values = {}
                    for phase in ('train','validation'):
                        pooled = []
                        for positions in indices[phase]:
                            norm = (z[positions]-cp['mu'].numpy()[:-1])/cp['sd'].numpy()[:-1]
                            x = np.empty((2,z.shape[1]+1),np.float32)
                            x[:,:-1] = np.stack([norm[:40].mean(0),norm[40:].mean(0)])
                            x[:,-1] = (np.array([1.,-1.])-float(cp['mu'][-1]))/float(cp['sd'][-1])
                            pooled.append(x)
                        values[phase] = torch.from_numpy(np.stack(pooled))
                    cache[family] = (values, cp['mu'].clone(), cp['sd'].clone())
                values, mu, sd = cache[family]
                assert torch.equal(mu,cp['mu']) and torch.equal(sd,cp['sd'])
        model = job.model(family,seed,row['dimension']).eval(); model.load_state_dict(cp['state'])
        initial = job.model(family,seed,row['dimension']).eval()
        with torch.no_grad():
            maps.append(dict(family=family,seed=seed,total_parameters=sum(p.numel() for p in model.parameters()),
                effective_map_relative_change=float(torch.linalg.vector_norm(effective_map(model)-effective_map(initial))/torch.linalg.vector_norm(effective_map(initial)))))
        for phase in ('train','validation'):
            x = values[phase]
            with torch.no_grad():
                logits = forward(model,x)
                ref = reference.loc[reference.arm.eq(row['arm']) & reference.seed.eq(seed) & reference.phase.eq(phase)].sort_values('date').logit.to_numpy()
                error=float(np.max(np.abs(logits.numpy()-ref)))
                np.testing.assert_allclose(logits,ref,atol=5e-5,rtol=5e-5)
                output.append(dict(family=family,seed=seed,phase=phase,selected_step=row['step'],mean_logit=float(logits.mean()),
                    std_logit=float(logits.std()),bce=float(F.binary_cross_entropy_with_logits(logits,labels[phase])),folding_max_logit_error=error))
            if seed == 42:
                flat=x[...,:-1].numpy().reshape(-1,row['dimension'])
                tr=values['train'][...,:-1].numpy().reshape(-1,row['dimension'])
                geometry.append(dict(family=family,phase=phase,rms=float(np.sqrt(np.mean(flat**2))),
                    balanced_mean_rms=float(np.sqrt(np.mean(flat.mean(0)**2))),
                    mean_shift_over_train_pool_std=float(np.sqrt(np.mean((flat.mean(0)-tr.mean(0))**2))/np.sqrt(np.mean(tr.var(0)))),
                    **spectrum(flat)))
        _, gt = gradients(model,values['train'],labels['train'])
        _, gv = gradients(model,values['validation'],labels['validation'])
        for prefix in (['adapter.','core.proj.'] if family != 'old' else ['proj.']):
            t = torch.cat([v for k,v in gt.items() if k.startswith(prefix)])
            v = torch.cat([v for k,v in gv.items() if k.startswith(prefix)])
            gradients_rows.append(dict(family=family,seed=seed,component=prefix,
                base_train_gradient_norm=float(t.norm()),validation_gradient_norm=float(v.norm()),
                base_train_validation_cosine=cos(t,v)))
        print('checked',family,seed,flush=True)
    for name, rows in [('logits',output),('geometry',geometry),('local_gradients',gradients_rows),('effective_maps',maps)]:
        pd.DataFrame(rows).to_csv(OUT/f'{name}.csv',index=False)
    job.immutable(OUT/'input_manifest.json',dict(files={str(p.resolve()):job.sha(p) for p in sorted(set(files))}))
    job.write(OUT/'complete.json',dict(status='complete',read_only=True,heads=12,new_optimizer_updates=0,
        no_new_test_predictions=True,files={name:job.sha(OUT/name) for name in ['scope.json','input_manifest.json','logits.csv','geometry.csv','local_gradients.csv','effective_maps.csv']}))


if __name__=='__main__':
    with job.threadpool_limits(limits=4):
        main()

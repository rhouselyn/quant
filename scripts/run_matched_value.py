"""Cross the conditioning basket with the payoff label, holding the estimator fixed."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import hybrid_portfolio as book
import hybrid_trial
import run_analogue_policy as memories
import run_mean_policy as old
from hybrid_persistent import O,OUT,ROOT,read,save,sha

PROTOCOL = ROOT/'docs/research_20261213_matched_value_protocol.md'
CANDIDATES = ('FULL','BINARY')
CELLS = ('OO','ON','NO','NN')
ARMS = (*CANDIDATES,*CELLS)
PACKAGES = ('scipy','scikit-learn','threadpoolctl')
NEEDS = ['analogue_policy_a001_report','mean_policy_a001_report']
DEPS = [Path(m.__file__) for m in (old,memories,memories.pair,memories.pair.lp,memories.policy)]
PREV = O/'analogue_policy_v1/a001'
COLS = ['v'+str(i) for i in range(768)]


def inputs():
    files = old.inputs()+memories.inputs()
    archive = ROOT/'docs/evidence/20261213_analogue_policy'
    assert sha(PREV/'summary.json')==sha(archive/'summary.json')==read(archive/'archive.json')['summary.json']
    files += book.locked(PREV/'summary.json',PREV/'scenarios.parquet',PREV/'memory.parquet',PREV/'fit.json')
    for module,base in [(old,O/'mean_policy_v1/a001'),(memories,PREV)]:
        f = Path(module.__file__)
        prior = base/'source'/f.name
        assert sha(prior)==sha(f)
        files += book.locked(base/'manifest.json',prior)
    return files+[archive/'archive.json',archive/'summary.json']


def pad(z):
    # Last tag (long/short) is constant within each block. Zero columns are dropped by estimate.
    groups = np.asarray(z).reshape(len(z),6,128)
    return np.pad(groups,((0,0),(0,0),(0,1))).reshape(len(z),6*129)


def matched():
    old_x,old_y,old_days = old.arrays('train')
    current = pd.read_parquet(PREV/'scenarios.parquet').set_index('date')
    assert len(current)==355 and current.n_long.eq(20).all() and current.n_short.eq(10).all()
    common = old_days.intersection(current.index)
    assert len(common)==195 and common.year.value_counts().sort_index().tolist()==[40,40,29,18,10,28,30]
    ix = old_days.get_indexer(common)
    new_x = pad(current[COLS].to_numpy())
    new_y = (current.long-current.short).to_numpy()
    j = current.index.get_indexer(common)
    assert min(ix)>=0 and min(j)>=0 and np.isfinite(new_x).all()
    labeled = old_y[ix]-.08/52.+.12*7/365
    banks = {'FULL':(new_x,new_y,current.index)}
    for k in CELLS:
        banks[k] = (old_x[ix] if k[0]=='O' else new_x[j],
                    labeled if k[1]=='O' else new_y[j],common)
    return banks


def fit_one(x,y,days):
    assert np.isfinite(x).all() and np.isfinite(y).all() and days.is_unique
    full = old.estimate(x,y)
    reduced = {}
    for year in sorted(set(days.year)):
        keep = days.year!=year
        reduced[str(year)] = old.estimate(x[keep],y[keep])
    assert len(reduced)==7 and not any(np.array(full['keep']).reshape(6,129)[:,128])
    return dict(full=full,reduced=reduced,n=len(y),first=str(days[0].date()),last=str(days[-1].date()))


def preflight():
    inputs()
    x,y,t = old.arrays('train')
    a,_ = old.decompose(x,old.estimate(x,y))
    b,_ = old.decompose(x,read(old.BASE/'fit.json'))
    np.testing.assert_allclose(a,b,atol=1e-10,rtol=0)
    banks = matched()
    f,g,d = banks['FULL']
    r,*_ = memories.pair.proxy()
    partial = []
    for p in memories.CACHES:
        with np.load(p,allow_pickle=False) as data:
            block,n = memories.pool(data,r,d)
        assert n.sum()==len(d)*30
        partial.append(block)
    np.testing.assert_array_equal(pad(np.hstack(partial)),f)
    save(OUT/'ready.json',dict(replication=float(abs(a-b).max()),legacy=len(t),new=len(d),joint=len(banks['NN'][2])))


def fit():
    rules = {}
    for k,v in matched().items():
        rules[k] = fit_one(*v)
        print('fit',k,rules[k]['n'],flush=True)
    save(OUT/'fit.json',rules)


def estimates(x,days,spec):
    y,parts = old.decompose(x,spec['full'])
    z = pd.DataFrame(parts,index=days,columns=[f'{s}_{leg}' for s in old.SEEDS for leg in ('L','S')])
    z['offset'] = spec['full']['MEAN'][0]
    z['gap'] = y
    values = np.stack([old.decompose(x,rule)[0] for rule in spec['reduced'].values()])
    z['uncertainty'] = values.std(axis=0)*np.sqrt(len(values)-1.)
    return z


def make(phase,arms):
    models = read(OUT/'fit.json')
    r,active = book.roster(phase)
    days = active.index[active]
    chunks = []
    for file in memories.CACHES:
        with np.load(file,allow_pickle=False) as data:
            block,n = memories.pool(data,r,days)
        assert n.sum()==len(days)*30
        chunks.append(block)
    inputs = dict(N=pad(np.hstack(chunks)))
    if any(k.startswith('O') for k in arms):
        inputs['O'] = old.arrays(phase,days)[0]
    frame,plans = pd.DataFrame(index=active.index),[]
    for name in arms:
        key = 'FULL' if name=='BINARY' else name
        values = estimates(inputs['O' if key.startswith('O') else 'N'],days,models[key])
        path = old.path(r,active,values,binary=name=='BINARY')
        frame = frame.join(values.add_prefix(name+'_')).join(path.add_prefix(name+'_'))
        plans.append(book.decision(name,active,path.share,'tail'))
    assert frame.shape[1]<99
    return pd.concat(plans,ignore_index=True),frame.rename_axis('date').reset_index()


if __name__=='__main__':
    with threadpool_limits(limits=1):
        hybrid_trial.run(sys.modules[__name__])

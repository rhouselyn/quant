"""Only the three frozen directional logits vary. Perf windows contain settled P&L only."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

import adaptive_members as mix
import hybrid_portfolio as book
import hybrid_scenarios as fixed
import rotation_trial as trial
from hybrid_persistent import O,OUT,ROOT,read,save,sha

PROTOCOL = ROOT/'docs/research_20261214_head_rotation_protocol.md'
SOURCE = O/'bce_timing_v1/a001'
ARCHIVE = ROOT/'docs/evidence/20261214_bce_timing'
SEEDS = (42,43,44)
CANDIDATES = tuple(f'{mode}_{rule}_{key}' for mode in ('LOG','MIX') for rule in mix.RULES for key in mix.WINDOWS)
ARMS = CANDIDATES+('UNIFORM',)
NEEDS = ['bce_timing_a001_report']
DEPS = [Path(mix.__file__)]


def inputs():
    hashes = read(ARCHIVE/'archive.json')
    files = [ARCHIVE/'archive.json']
    for name in ('summary.json','receipts.json'):
        assert sha(ARCHIVE/name)==hashes[name]
        files.append(ARCHIVE/name)
    assert sha(SOURCE/'summary.json')==hashes['summary.json']
    return files+book.locked(SOURCE/'summary.json',*(SOURCE/f'{p}_{k}.parquet'
        for p in fixed.PHASES for k in ('signals','weekly')))


def load(phase):
    r,active = book.roster(phase)
    raw = pd.read_parquet(book.frame_path(phase))
    t = book.Tape(raw,active.index)
    c = mix.clock(t.raw,active)
    signals = pd.read_parquet(SOURCE/f'{phase}_signals.parquet').set_index('date')
    assert signals.index.equals(active.index[active]) and not signals.isna().any().any()
    z = signals[[f'z{k}' for k in SEEDS]].astype(float).reindex(c.index)
    old = book.legacy(c.index,phase)
    assert old.notna().equals(active)
    np.testing.assert_array_equal(z.mean(axis=1).gt(0),old.gt(0))
    ref = pd.read_parquet(SOURCE/f'{phase}_weekly.parquet')
    labels = [f'BASE__S{k}' for k in SEEDS]
    net = ref[ref.fee.eq(10)].pivot(index='date',columns='arm',values='net')[labels]
    assert net.index.equals(c.index) and np.isfinite(net.values).all()
    errors = {}
    for j,k in enumerate(labels):
        plan = book.decision(k,c.active,z.iloc[:,j].gt(0))
        target = t.dense(book.orders(r,plan))
        errors[k] = book.assert_same(t.replay(target,*book.COSTS[0]),ref[ref.arm.eq(k)&ref.fee.eq(10)])
    return r,c,z,net,old,errors


def combine(logits,net,known,mode,rule):
    z = np.asarray(logits,float)
    if z.shape!=(3,) or not np.isfinite(z).all() or mode not in ('LOG','MIX'):
        raise ValueError('bad logits or recipe')
    scores = mix.evidence(net,known)
    counts = mix.votes(scores,rule)
    weights = mix.normalize(counts)
    target = float(z@counts>0.) if mode=='LOG' else float(counts[z>0.].sum()/counts.sum())
    return target,weights,scores


def design(phase,arms):
    r,c,z,net,old,_ = load(phase)
    allocations,orders = trial.references(phase,r,c.active,old.gt(0))
    windows = {k:mix.windows(c,k) for k in mix.WINDOWS}
    trace = []
    pnl = net.to_numpy()
    for arm in arms:
        mode,rule,key = ('MIX','RANK','W1') if arm=='UNIFORM' else arm.split('_')
        share = np.zeros(len(c))
        for i in np.flatnonzero(c.active):
            when,logits = c.decision.iloc[i],z.iloc[i].to_numpy()
            idx = windows[key][i]
            if arm=='UNIFORM':
                idx = idx[:0]
            share[i],weight,scores = combine(logits,pnl,idx,mode,rule)
            blinded = pnl.copy()
            blinded[(c.ready>=when).to_numpy()] = np.nan
            q,w,b = combine(logits,blinded,idx,mode,rule)
            np.testing.assert_array_equal(np.r_[share[i],weight,scores],np.r_[q,w,b])
            assert not len(idx) or c.ready.iloc[idx[-1]]<when
            old_long = float(old.iloc[i]>0.)
            if np.all(logits>0.) or np.all(logits<=0.) or (mode=='LOG' and not len(idx)):
                assert share[i]==old_long
            trace.append(dict(date=c.index[i],arm=arm,decision=when,n=len(idx),
                earliest=c.ready.iloc[idx[0]] if len(idx) else pd.NaT,
                latest=c.ready.iloc[idx[-1]] if len(idx) else pd.NaT,
                changed=share[i]!=old_long,original=old_long,long_share=share[i],
                **{f'{kind}{s}':value for kind,values in [('z',logits),('w',weight),('score',scores)]
                   for s,value in zip(SEEDS,values)}))
        plan = book.decision(arm,c.active,share)
        allocations.append(plan)
        orders.append(book.orders(r,plan).assign(arm=arm))
    frames = pd.DataFrame(trace)
    assert len(frames)==len(arms)*c.active.sum() and not frames.duplicated(['arm','date']).any()
    return dict(allocation=pd.concat(allocations,ignore_index=True),intents=pd.concat(orders,ignore_index=True),
                scenarios=frames,shadow=c.join(net).reset_index())


def diagnose(arms,frames,w):
    out = {}
    for arm,g in frames['scenarios'].groupby('arm'):
        filled = g.n.gt(0)
        mixed = g.long_share.between(0.,1.,inclusive='neither')
        age = (g.decision-g.latest).dt.total_seconds()/86400.
        out[arm] = dict(weeks=len(g),adjustable=int(filled.sum()),changed=int(g.changed.sum()),
                        mixed=int(mixed.sum()),mean_long=float(g.long_share.mean()),
                        nonuniform=int(g[[f'w{s}' for s in SEEDS]].max(axis=1).gt(1./3).sum()),
                        min_age_days=float(age.min()) if filled.any() else None)
    return out


def preflight():
    inputs()
    r,c,z,net,old,errors = load('validation')
    assert len(c)==153 and c.active.sum()==140 and not c.active.iloc[:13].any()
    for i in np.flatnonzero(c.active):
        a,w,_ = combine(z.iloc[i],net,np.array([],int),'LOG','WIN')
        assert a==float(old.iloc[i]>0.) and (w==1./3).all()
    save(OUT/'ready.json',dict(identity=errors,active=int(c.active.sum()),paths=fixed.review.check()))


if __name__=='__main__':
    trial.run(sys.modules[__name__])

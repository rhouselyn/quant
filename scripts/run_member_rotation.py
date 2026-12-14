"""Run a causal two-level model rotation, including frozen equal-weight identity checks."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

import adaptive_members as mix
import hybrid_portfolio as book
import hybrid_scenarios as fixed
import member_books as members
import rotation_trial as trial
from hybrid_persistent import OUT,ROOT,save

PROTOCOL = ROOT/'docs/research_20261214_member_rotation_protocol.md'
ARMS = tuple(f'{layer}_{rule}_{key}' for layer in ('H','E','S') for rule in mix.RULES for key in mix.WINDOWS)
NEEDS = book.PRODUCERS
DEPS = [Path(m.__file__) for m in (mix,members)]


def inputs():
    return members.dependencies()


def split(x):
    return x[:15].reshape(5,3),x[15:20],x[20:]


def select(q,net,period,rule,layer):
    info = mix.evidence(net,period)
    a,b,w = mix.hierarchy(q.z,q.lr,q.sr,split(info),rule,layer)
    return q.long[a],q.short[b],np.concatenate([v.ravel() for v in w])


def design(phase,arms):
    t,r,c,sets,net = members.load(phase)
    old = book.legacy(c.index,phase)
    assert old.notna().equals(c.active)
    alloc,orders = trial.references(phase,r,c.active,old.gt(0))
    windows = {k:mix.windows(c,k) for k in mix.WINDOWS}
    refs = r.sort_values(['date','side','rank']).groupby(['date','side']).symbol.agg(set)
    trace = []
    for arm in arms:
        layer,rule,key = arm.split('_')
        alloc.append(book.decision(arm,c.active,old.gt(0)))
        rows = []
        for i,(d,q,known) in enumerate(zip(c.index,sets,windows[key])):
            if q is None:
                continue
            l,s,weights = select(q,net,known,rule,layer)
            if i%13==0 or i==len(c)-1:
                perturbed = net.copy()
                perturbed[c.ready>=c.decision.iloc[i]] = np.nan
                check = select(q,perturbed,known,rule,layer)
                for v,w in zip((l,s,weights),check):
                    np.testing.assert_array_equal(v,w)
            li,si = t.names[l],t.names[s]
            assert len(li)==len(set(li))==20 and len(si)==len(set(si))==10 and t.allowed[i,s].all()
            dl,ds = len(set(li)-refs[d,1]),len(set(si)-refs[d,-1])
            side = 1 if old.at[d]>0 else -1
            target = li if side==1 else si
            rows.extend((d,k,side,1./len(target)) for k in target)
            newest = c.ready.iloc[known[-1]] if len(known) else pd.NaT
            earliest = c.ready.iloc[known[0]] if len(known) else pd.NaT
            assert not len(known) or newest<c.decision.at[d]
            if not len(known):
                assert dl==ds==0
            trace.append(dict(date=d,arm=arm,side=side,n=len(known),oldest=earliest,latest=newest,
                              decision=c.decision.at[d],changed_long=dl,changed_short=ds,
                              changed=dl if side==1 else ds,
                              **dict(zip(members.NAMES,weights))))
        intent = pd.DataFrame(rows,columns=book.KEY+['side','target'])
        orders.append(intent.assign(arm=arm))
    rotation = pd.DataFrame(trace)
    assert len(rotation)==len(arms)*c.active.sum() and not rotation.duplicated(['date','arm']).any()
    return dict(allocation=pd.concat(alloc,ignore_index=True),intents=pd.concat(orders,ignore_index=True),
                scenarios=rotation,shadow=c.join(pd.DataFrame(net,index=c.index,columns=members.NAMES)).reset_index())


def diagnose(arms,frames,w):
    results = {}
    for k,v in frames['scenarios'].groupby('arm'):
        gap = (v.decision-v.latest).dt.total_seconds()/86400
        results[k] = dict(decisions=len(v),weighted=int(v.n.gt(0).sum()),weeks=int(v.changed.gt(0).sum()),
                          total=int(v.changed.sum()),mean_long=float(v.changed_long.mean()),
                          mean_short=float(v.changed_short.mean()),min_age_days=float(gap.min()),
                          mean_observations=float(v.loc[v.n>0,'n'].mean()))
    return results


def preflight():
    inputs()
    t,r,c,sets,net = members.load('validation')
    assert len(sets)==153 and c.active.sum()==140 and net.shape==(153,25)
    assert not c.active.iloc[:13].any()
    assert (c.ready>c.decision).all()
    dates = c.index[c.active]
    check = 0
    for i,q in enumerate(sets):
        if q is None:
            continue
        expected = r[r.date==c.index[i]].sort_values('rank')
        for layer in ('E','S','H'):
            a,b,w = select(q,net,np.array([],dtype=int),'RANK',layer)
            assert list(t.names[a])==expected[expected.side==1].symbol.tolist()
            assert list(t.names[b])==expected[expected.side==-1].symbol.tolist()
            check += 1
    # Independently price the reconstructed equal-weight account before ranking variants.
    side = book.legacy(c.index,'validation').gt(0)
    ref = pd.read_parquet(fixed.NET/'validation_weekly.parquet')
    intents = book.orders(r,book.decision('BASE',c.active,side))
    errors = {str(f):book.assert_same(t.replay(t.dense(intents),f,rate),
            ref[ref.arm.eq('BASE')&ref.fee.eq(f)]) for f,rate in book.COSTS}
    save(OUT/'ready.json',dict(checked=check,first_active=str(dates[0]),seeds=members.EPOCHS,
         identity=errors,path_tests=fixed.review.check()))


if __name__=='__main__':
    trial.run(sys.modules[__name__])

"""Additional pretrade inference for a verified independent model, without any old head."""
from dataclasses import asdict

import numpy as np
import pandas as pd
import torch

import december_intents as t
from hybrid_persistent import O,read,sha


def vectors():
    """Equivalent to the archived upstream selector, using only the prior quarter's eligibility."""
    eligible = set(read(t.ELIG)['rz'])
    scores,features = [],{}
    for s in t.study.trained.SEEDS:
        path = t.DEC/f'old/s{s}.npz'
        assert read(t.DEC/'old.json')['files'][path.name]==sha(path)
        with np.load(path,allow_pickle=False) as d:
            np.testing.assert_array_equal(d['dates'],t.WINDOW)
            if scores:
                np.testing.assert_array_equal(d['available'],mask)
                np.testing.assert_array_equal(d['symbols'],symbols)
            mask,symbols = d['available'],d['symbols']
            raw = np.where(mask,d['score'],np.nan)
            scores.append(((raw-np.nanmean(raw,axis=1,keepdims=True))/
                            (np.nanstd(raw,axis=1,keepdims=True)+1.e-6)).astype(np.float32))
            features[s] = d['z']
    ranks = np.mean(scores,axis=0)
    ids,names = [],[]
    for day,q,have in zip(t.WINDOW,ranks,mask,strict=True):
        assert str((day-pd.offsets.QuarterEnd(1)).to_period('Q'))=='2026Q3'
        order = np.argsort(-q,kind='stable')
        valid = have & np.isfinite(q)
        upper = [j for j in order if valid[j]][:50]
        lower = [j for j in order[::-1] if valid[j] and j not in upper and
                 symbols[j].split('.')[0] in eligible][:10]
        group = upper[:40]+lower
        assert len(group)==len(set(group))==50
        ids.append(group)
        names.append(symbols[group].tolist())
    ref = pd.read_csv(t.TIMING/'baskets.csv',parse_dates=['date']).set_index('date').loc[t.WINDOW[0]]
    assert names[0]==ref.longs.split('|')+ref.shorts.split('|')
    side = np.r_[np.ones(40),-np.ones(10)]
    arrays = {s:torch.tensor(np.stack([np.column_stack([z[j,pos],side])
                          for j,pos in enumerate(ids)]),dtype=torch.float32) for s,z in features.items()}
    return arrays,names


def independent(seq,key):
    """Reprice scores using pre-trade features at 295 historical decisions and ten extension points."""
    heads = {s:read(t.MATCH/f'fit_{s}.json')[key] for s in t.study.trained.SEEDS}
    folder = O/'matched_loss_v1'/read(t.MATCH/'manifest.json')['attempt']
    target = pd.read_parquet(folder/'test_scenarios.parquet')
    ref = target[target.arm.eq(key)].set_index('date')
    assert ref.index.equals(pd.DatetimeIndex([x.date for x in seq[:295]]))
    extra,names = vectors()
    scores,check = {},{}
    for s,h in heads.items():
        assert h['seed']==s and h['objective']==key
        x = t.study.trained.current('test',s,ref.index)
        pred = t.study.trained.model.explain(h,x)[:,3]
        np.testing.assert_array_equal(pred,ref[f'score_{s}'].to_numpy())
        future = t.study.trained.model.explain(h,extra[s])[:,3]
        np.testing.assert_allclose(future[0],pred[-1],atol=2.e-5,rtol=1.e-4)
        assert (future[0]>0)==(pred[-1]>0)
        check[str(s)] = float(abs(future[0]-pred[-1]))
        scores[s] = np.r_[pred,future[1:]]
    matrix = np.stack(list(scores.values()),1)
    np.testing.assert_array_equal(matrix[:295].mean(1)>0,ref.choose_long)
    assert (matrix[294].mean()>0)==(np.mean([t.study.trained.model.explain(h,extra[s])[0,3]
                                             for s,h in heads.items()])>0)
    out = {row.date:z.tolist() for row,z in zip(seq,matrix,strict=True)}
    evidence = pd.DataFrame(dict(date=t.WINDOW,names=['|'.join(n) for n in names],
                            **{f'z{s}':scores[s][-10:] for s in heads}))
    return out,evidence,check


def new_orders(seq,bank,scores,spec):
    """No original position, score or ballot enters construction of the new holdings."""
    def clean(o):
        raw = asdict(o)
        old = raw.pop('old_long')
        market = t.policy.Market.pretrade(raw)
        assert market==t.policy.Market.pretrade(dict(raw,old_long=not old))
        return market
    markets = [clean(o) for o in seq]
    rows = []
    key = spec['head']
    for m,plans in t.policy.replay(markets,scores,bank):
        s = scores[m.date]
        full = t.policy.positions(t.core.sleeves(m,'BASE')[:2],t.policy.consensus(s)[0]>0.,0.)
        parts = [(key,full)]+[(k,plans[k][0]) for k in spec['extra']]
        for arm,orders in parts:
            rows.extend((pd.Timestamp(m.date),arm,side,n,w) for (side,n),w in orders.items())
    return t.pack(pd.DataFrame(rows,columns=t.KEY+['target']))


def compare_history(orders,spec):
    errors = {}
    for arch,batch,arms in [(t.MATCH,'matched_loss',[spec['head']]),(t.PORT,'matched_portfolio',spec['extra'])]:
        if arms:
            dest = O/(batch+'_v1')/read(arch/'manifest.json')['attempt']
            target = pd.read_parquet(dest/'test_intents.parquet')
            errors[batch] = t.compare(orders[orders.arm.isin(arms)&orders.date.le(t.WINDOW[0])],
                                      target[target.arm.isin(arms)])
    return errors

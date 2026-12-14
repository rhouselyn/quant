"""Relative model performance changes only the sleeve weights on eligible original names."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

import adaptive_members as mix
import hybrid_portfolio as book
import hybrid_scenarios as fixed
import member_books as members
import rotation_trial as trial
import stock_support as policy
from hybrid_persistent import OUT,O,ROOT,read,save,sha

PROTOCOL = ROOT/'docs/research_20261214_member_tilt_protocol.md'
PREV = O/'member_rotation_v1/a001'
EVIDENCE = ROOT/'docs/evidence/20261214_member_rotation'
NEEDS = [*book.PRODUCERS,'member_rotation_a001_report']
DEPS = [Path(m.__file__) for m in (mix,members,policy)]
ARMS = tuple(f'{style}_{w}' for style in ('FOLLOW','REVERSE') for w in mix.WINDOWS)
TAIL_GATE = True


def inputs():
    assert sha(EVIDENCE/'summary.json')==sha(PREV/'summary.json')==read(EVIDENCE/'archive.json')['summary.json']
    return (members.dependencies()+[EVIDENCE/'summary.json',EVIDENCE/'archive.json']+
            book.locked(PREV/'summary.json',PREV/'validation_shadow.parquet'))


def panels(phase):
    t,r,c,sets,net = members.load(phase)
    history = c.join(pd.DataFrame(net,index=c.index,columns=members.NAMES)).reset_index()
    if phase=='validation':
        pd.testing.assert_frame_equal(history,pd.read_parquet(PREV/'validation_shadow.parquet'),check_exact=True)
    by = {}
    for (date,side),g in r.groupby(['date','side']):
        i = c.index.get_loc(date)
        if not c.active.iloc[i]:
            continue
        pos = t.names.get_indexer(g.symbol)
        assert (pos>=0).all()
        matrix = policy.membership(sets[i],pos,side)
        by[i,side] = (g.symbol.tolist(),g['tail'].to_numpy(float),matrix)
    return r,c,by,history,net


def design(phase,arms):
    r,c,by,history,net = panels(phase)
    side = book.legacy(c.index,phase).gt(0.)
    alloc,orders = trial.references(phase,r,c.active,side)
    windows = {w:mix.windows(c,w) for w in mix.WINDOWS}
    rows = []
    for arm in arms:
        style,key = arm.split('_')
        targets = []
        for i,d in enumerate(c.index):
            if not c.active.iloc[i]:
                continue
            live = 1 if side.at[d] else -1
            known = windows[key][i]
            score = mix.evidence(net,known)
            masked = net.copy()
            masked[c.ready.ge(c.decision.at[d]).to_numpy()] = np.nan
            np.testing.assert_array_equal(score,mix.evidence(masked,known))
            votes = policy.ballots(score,style)
            moved,detail = {},[]
            for sign,tickets in zip((1,-1),votes,strict=True):
                stocks,w,inclusion = by[i,sign]
                f,delta = policy.tilt(w,inclusion,tickets)
                if not len(known):
                    np.testing.assert_array_equal(w,f)
                moved[sign] = float(np.abs(f-w).sum()/2)
                detail.extend([s,sign,float(a),float(b),float(v)] for s,a,b,v in zip(stocks,w,delta,f))
                if sign==live:
                    targets.extend((d,name,sign,float(weight)) for name,weight in zip(stocks,f))
            rows.append(dict(date=d,arm=arm,side=live,n=len(known),decision=c.decision.at[d],
                 latest=c.ready.iloc[known[-1]] if len(known) else pd.NaT,
                 transfer=moved[live],long_move=moved[1],short_move=moved[-1],
                 detail=json.dumps(detail,allow_nan=False,separators=(',',':')),
                 **dict(zip(members.NAMES[:15]+members.NAMES[-5:],np.concatenate(votes),strict=True))))
        intent = pd.DataFrame(targets,columns=book.KEY+['side','target'])
        assert not intent.duplicated(book.KEY).any()
        np.testing.assert_allclose(intent.groupby('date').target.sum(),1.,atol=1.e-12,rtol=0.)
        expected = orders[1][orders[1].target>0.].set_index(book.KEY+['side']).target.sort_index()
        assert expected.index.equals(intent.set_index(book.KEY+['side']).target.sort_index().index)
        alloc.append(book.decision(arm,c.active,side,'tail'))
        orders.append(intent.assign(arm=arm))
    trace = pd.DataFrame(rows)
    assert len(trace)==c.active.sum()*len(arms)
    return dict(allocation=pd.concat(alloc,ignore_index=True),intents=pd.concat(orders,ignore_index=True),
                scenarios=trace,shadow=history)


def diagnose(arms,frames,w):
    out = {}
    for arm,q in frames['scenarios'].groupby('arm'):
        ages = (q.decision-q.latest).dt.total_seconds()/86400.
        assert ages.min()>0.
        out[arm] = dict(active=len(q),changed=int((q.transfer>1.e-12).sum()),mean=float(q.transfer.mean()),
                        max=float(q.transfer.max()),min_age_days=float(ages.min()))
        for fee,_ in book.COSTS:
            row = w[w.fee==fee].pivot(index='date',columns='arm',values='net')
            d = (row[arm]-row.TAIL)*1.e4
            out[arm][str(fee)] = dict(bp=float(d.mean()),trim10=float(np.sort(d)[:-10].mean()),
                     deleted={str(y):float(d[d.index.year!=y].mean()) for y in row.index.year.unique()})
    return out


def preflight():
    inputs()
    r,c,by,history,net = panels('validation')
    checks = 0
    for (i,side),(_,w,mat) in by.items():
        for style in ('FOLLOW','REVERSE'):
            p = policy.ballots(np.zeros(25),style)[int(side<0)]
            np.testing.assert_array_equal(policy.tilt(w,mat,p)[0],w)
            checks += 1
    assert checks==560 and len(history)==153 and len(net)==153
    for k in ARMS:
        assert len(mix.windows(c,k.split('_')[1]))==153
    save(OUT/'ready.json',dict(exact=checks,shadow=sha(PREV/'validation_shadow.parquet'),paths=fixed.review.check()))


if __name__=='__main__':
    trial.run(sys.modules[__name__])

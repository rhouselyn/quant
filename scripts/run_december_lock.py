"""Freeze research targets before receiving a daily observation. No account pricing."""
from pathlib import Path
from hashlib import sha256
import sys

import numpy as np
import pandas as pd

import december_intents as t
import december_heads as h
from hybrid_persistent import ROOT,OUT,O,read,save,sha,publish

PROTOCOL = ROOT/'docs/research_20261214_december_lock_protocol.md'
PRIVATE = OUT/'sealed'
FIRST = O/'december_lock_v1/a001'
OPEN = pd.Timestamp('2026-12-14 09:30',tz='Asia/Shanghai')
READY = pd.Timestamp('2026-12-14 18:00',tz='Asia/Shanghai')


def now():
    return pd.Timestamp.now(tz='Asia/Shanghai')


def identity(d):
    """Exact digest with canonical side, ticker and target ordering."""
    x = t.pack(d)
    assert len(x)>0 and not x.duplicated(t.KEY).any()
    return sha256(x.to_csv(index=False,lineterminator='\n',float_format='%.17g').encode()).hexdigest()


def verify_orders(orders,spec):
    assert np.isfinite(orders.target).all() and orders.target.gt(0).all()
    assert set(orders.arm)==set(spec['arms']) and not orders.duplicated(t.KEY).any()
    assert set(orders.side)=={-1,1}
    q = orders.groupby(['date','arm']).target.sum().unstack()
    np.testing.assert_allclose(q.values,1.,atol=1.e-12,rtol=0)
    assert len(q)==304 and q.index[-10:].equals(t.WINDOW)
    out = {}
    for arm,v in orders.groupby('arm'):
        out[arm] = {str(n):identity(v[v.date<=q.index[n-1]]) for n in (295,302,303,304)}
    return out


def earlier():
    if OUT==FIRST:
        return None
    manifest = read(OUT/'manifest.json')['files']
    p = FIRST/'summary.json'
    if str(p) not in manifest:
        return None
    assert sha(p)==manifest[str(p)]
    return read(p)


def preflight():
    spec,_,_ = t.sources()
    assert now()<READY
    original = read(t.DEC/'lock.json')
    assert original['dates']==304 and t.WINDOW[8:].strftime('%Y-%m-%d').tolist()==['2026-12-04','2026-12-11']
    for k,value in original['files'].items():
        assert sha(t.DEC/k)==value
    assert all(sha(t.DEC/'old'/file)==val for file,val in read(t.DEC/'old.json')['files'].items())
    seq = t.observations()
    assert len(seq)==304
    save(OUT/'ready.json',dict(spec=spec,days=304,q1=sha(t.SNAP/'snapshot/weekly.parquet'),
                               old_lock=sha(t.DEC/'lock.json')))
    print('audit conditions prepared',len(spec['arms']),'accounts',flush=True)


def generate():
    spec = read(OUT/'ready.json')['spec']
    assert now()<READY
    seq = t.observations()
    bank = t.shocks(seq)
    control,checks = t.old_orders(seq,bank)
    p = t.shocks(seq[:303])
    assert all(p[k]==bank[k] and p[k]['through']<=k for k in p)
    v = t.old_orders(seq[:303],p)[0]
    checks['old_prefix'] = t.compare(v,control[control.date<=t.NEXT])
    out = [control]
    PRIVATE.mkdir(exist_ok=True)
    if spec['head']:
        scores,bridge,errors = h.independent(seq,spec['head'])
        checks['score_error'] = errors
        orders = h.new_orders(seq,bank,scores,spec)
        checks.update(h.compare_history(orders,spec))
        ext = h.new_orders(seq[:303],p,{k:scores[k] for k in p},spec)
        checks['independent_prefix'] = t.compare(ext,orders[orders.date<=t.NEXT])
        save(PRIVATE/'inputs.parquet',bridge)
        out.append(orders)
    frame = t.pack(pd.concat(out,ignore_index=True))
    digests = verify_orders(frame,spec)
    prev = earlier()
    if prev:
        for k,v in prev['targets'].items():
            assert digests[k]==v
        checks['previous_accounts'] = len(prev['targets'])
    save(PRIVATE/'targets.parquet',frame)
    timestamp = now()
    assert timestamp<READY
    seal = dict(spec=spec,days=len(seq),checks=checks,targets=digests,created=timestamp.isoformat(),
                before_open=bool(timestamp<OPEN),before_label=bool(timestamp<READY),
                components={str(f.relative_to(OUT)):sha(f) for f in PRIVATE.glob('*.parquet')})
    save(OUT/'locked.json',seal)
    print('offline targets sealed at',seal['created'],flush=True)


def report():
    seal = read(OUT/'locked.json')
    for f,v in seal['components'].items():
        assert sha(OUT/f)==v
    orders = pd.read_parquet(PRIVATE/'targets.parquet')
    assert verify_orders(orders,seal['spec'])==seal['targets']
    assert pd.Timestamp(seal['created'])<READY and seal['before_label']
    assert pd.Timestamp(seal['created'])<=now()
    assert seal['spec']==read(OUT/'ready.json')['spec']
    save(OUT/'summary.json',dict(**seal,files={**seal['components'],'locked.json':sha(OUT/'locked.json'),
                                             'ready.json':sha(OUT/'ready.json')}))
    print('sealed',seal['days'],'weeks',len(seal['targets']),'accounts, no new returns',flush=True)


if __name__=='__main__':
    stage = sys.argv[1]
    if stage=='publish':
        assert now()<READY
        spec,needs,files = t.sources()
        if sys.argv[2]!='a001' and (FIRST/'summary.json').is_file():
            files.append(FIRST/'summary.json')
            needs.append('december_lock_a001_report')
        steps = dict(preflight=['ready.json'],generate=['locked.json','sealed/targets.parquet'],
                     report=['summary.json'])
        if spec['head']:
            steps['generate'].append('sealed/inputs.parquet')
        deps = t.fixed.deps()+[Path(m.__file__) for m in (*t.MODULES,h,t)]
        publish(Path(__file__),sys.argv[2],lambda:files,steps,needs,protocol=PROTOCOL,
                deps=list(dict.fromkeys(deps)))
    else:
        dict(preflight=preflight,generate=generate,report=report)[stage]()

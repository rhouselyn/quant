"""Generate but never price supplemental stateless targets from sealed dated observations."""
from pathlib import Path
import sys

import pandas as pd

import run_december_lock as earlier
import run_plain_guard as study
from hybrid_persistent import O,ROOT,OUT,read,sha,save,publish

PROTOCOL = ROOT/'docs/research_20261214_plain_lock_protocol.md'
DUAL = O/'dual_lock_v1/a001'
PLAIN = O/'plain_guard_v1/a001'
policy,t = study.plain,earlier.t
ARMS = list(policy.ARMS)
SEALED = OUT/'sealed'


def inputs():
    paths = study.inputs()+study.common.signed('dual_lock',DUAL,['locked.json'])
    lock = read(DUAL/'summary.json')
    assert lock['before_label'] and lock['days']==304
    for k in ('targets.parquet','extension.json'):
        file = DUAL/'sealed'/k
        assert sha(file)==lock['components'][str(file.relative_to(DUAL))]
        paths.append(file)
    paths.extend([ROOT/'docs/research_20261214_dual_lock_results.md',
        ROOT/'docs/research_20261214_plain_guard_protocol.md',PLAIN/'manifest.json'])
    frozen = read(PLAIN/'manifest.json')['files']
    for m in (study,policy,policy.windows,policy.depth,study.ancestor):
        q = PLAIN/'source'/Path(m.__file__).name
        assert sha(q)==frozen[str(q)]==sha(Path(m.__file__))
        paths.append(q)
    return paths


def preflight():
    inputs()
    assert earlier.now()<earlier.READY
    save(OUT/'ready.json',dict(arms=ARMS,inputs=sha(DUAL/'summary.json'),
          initial=sha(study.ancestor.KIT/'summary.json')))


def run_cases(seq,models):
    orders = []
    for item in seq:
        assert set(item['market'])==set(policy.FIELDS)
        assert set(item)=={'market','version','features','shock'}
        result = policy.step(item,models)
        assert result['active']
        day = pd.Timestamp(result['date'])
        for k,g in result['targets'].items():
            orders.extend((day,k,r['side'],r['symbol'],r['weight']) for r in g)
    return t.pack(pd.DataFrame(orders,columns=t.KEY+['target']))


def check_pulse(all_targets):
    ref = pd.read_parquet(DUAL/'sealed/targets.parquet',filters=[('arm','=','XBOTH')])
    new = all_targets[all_targets.arm.eq('PULSE')].assign(arm='XBOTH')
    return t.compare(ref,new)


def generate():
    assert earlier.now()<earlier.READY
    p = DUAL/'sealed/extension.json'
    assert sha(p)==read(DUAL/'summary.json')['components'][str(p.relative_to(DUAL))]
    extra = [policy.project(v) for v in read(p)]
    assert [v['market']['date'] for v in extra]==t.WINDOW[1:].strftime('%Y-%m-%d').tolist()
    weights = policy.core.load_models(study.ancestor.KIT/'weights')
    base = run_cases(study.requests('test'),weights)
    after = run_cases(extra,weights)
    reverse = run_cases(reversed(extra),weights)
    pd.testing.assert_frame_equal(after,reverse,check_exact=True)
    complete = t.pack(pd.concat([base,after],ignore_index=True))
    digests = earlier.verify_orders(complete,dict(arms=ARMS))
    SEALED.mkdir(exist_ok=True)
    save(SEALED/'targets.parquet',complete)
    created = earlier.now()
    assert created<earlier.READY
    err = check_pulse(complete)
    save(OUT/'locked.json',dict(targets=digests,days=304,created=created.isoformat(),
          before_open=bool(created<earlier.OPEN),before_label=True,reverse=True,comparison=err,
          components={str((SEALED/'targets.parquet').relative_to(OUT)):sha(SEALED/'targets.parquet')}))
    print('four research accounts sealed at',created.isoformat(),flush=True)


def report():
    info = read(OUT/'locked.json')
    assert pd.Timestamp(info['created'])<earlier.READY and pd.Timestamp(info['created'])<=earlier.now()
    assert read(OUT/'ready.json')['inputs']==sha(DUAL/'summary.json')
    assert all(sha(OUT/name)==h for name,h in info['components'].items())
    orders = pd.read_parquet(SEALED/'targets.parquet')
    assert check_pulse(orders)==info['comparison']
    assert earlier.verify_orders(orders,dict(arms=ARMS))==info['targets']
    save(OUT/'summary.json',dict(**info,files={**info['components'],'locked.json':sha(OUT/'locked.json'),
                                            'ready.json':sha(OUT/'ready.json')}))
    print('full account identity verified, no pricing',flush=True)


if __name__=='__main__':
    stage = sys.argv[1]
    if stage=='publish':
        assert earlier.now()<earlier.READY
        modules = (*t.MODULES,t,earlier.h,earlier,study)
        deps = list(dict.fromkeys(t.fixed.deps()+study.DEPS+[Path(m.__file__) for m in modules]))
        stages = dict(preflight=['ready.json'],generate=['locked.json','sealed/targets.parquet'],report=['summary.json'])
        needs = list(dict.fromkeys(study.NEEDS+['dual_lock_a001_report']))
        publish(Path(__file__),sys.argv[2],inputs,stages,needs,deps=deps,protocol=PROTOCOL)
    else:
        dict(preflight=preflight,generate=generate,report=report)[stage]()

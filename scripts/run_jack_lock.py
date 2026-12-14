"""Freeze the JACK formula before maturity without consuming new prices."""
from pathlib import Path
import sys

import pandas as pd

import run_december_lock as earlier
import run_plain_kit as kit
import root_jack as jack
from hybrid_persistent import ROOT,OUT,O,read,save,sha,publish

PROTOCOL = ROOT/'docs/research_20261214_jack_lock_protocol.md'
SEALED = OUT/'sealed'
EXTRA = O/'dual_lock_v1/a001'
PLAIN = O/'plain_lock_v1/a001'
FIRST = O/'fragile_root_v1/a001'
t = earlier.t


def inputs():
    paths = kit.inputs()+kit.audit.signed('fragile_root',['test_intents.parquet','test_lock.json'])
    assert read(FIRST/'summary.json')['improved']==['JACK']
    for tag,base,key in [('plain_lock',PLAIN,'targets.parquet'),('dual_lock',EXTRA,'extension.json')]:
        paths += kit.audit.signed(tag,['locked.json'])
        lock = read(base/'summary.json')
        file = base/'sealed'/key
        assert lock['before_label'] and sha(file)==lock['components'][str(file.relative_to(base))]
        paths.append(file)
    src = O/'plain_kit_v1/a001/source'
    for m in (jack.slim,kit):
        frozen = src/Path(m.__file__).name
        assert sha(frozen)==sha(Path(m.__file__))==read(src.parent/'manifest.json')['files'][str(frozen)]
        paths.append(frozen)
    return paths+[ROOT/f'docs/research_20261214_{tag}_results.md' for tag in
                 ('plain_kit','plain_lock','dual_lock','fragile_root')]


def preflight():
    assert earlier.now()<earlier.READY
    inputs()
    save(OUT/'ready.json',dict(arms=['JACK'],validation=sha(FIRST/'summary.json'),
            contexts=sha(EXTRA/'sealed/extension.json')))


def extension():
    for request in read(EXTRA/'sealed/extension.json'):
        market = request['market']
        yield dict(version='plain/1',market={k:market[k] for k in ('date','active','trend','b0','p6','t2')},
                   features=request['features'],shock=request['shock'])


def collect(seq,models):
    rows = []
    for x in seq:
        v = jack.step(x,models)
        assert v['active']
        for name in ('JACK','SPLIT'):
            for r in v['targets'][name]:
                rows.append((pd.Timestamp(v['date']),name,r['side'],r['symbol'],r['weight']))
    return t.pack(pd.DataFrame(rows,columns=t.KEY+['target']))


def reconcile(data):
    ref = pd.read_parquet(PLAIN/'sealed/targets.parquet',filters=[('arm','=','SPLIT')])
    prev = pd.read_parquet(FIRST/'test_intents.parquet',filters=[('arm','=','JACK')])
    return dict(split=t.compare(ref,data[data.arm.eq('SPLIT')]),
                jack=t.compare(prev,data[data.arm.eq('JACK')&data.date.le(t.WINDOW[0])]))


def generate():
    assert earlier.now()<earlier.READY
    models = jack.slim.weights(kit.SOURCE/'weights')
    extra = list(extension())
    assert [v['market']['date'] for v in extra]==t.WINDOW[1:].strftime('%Y-%m-%d').tolist()
    after = collect(extra,models)
    pd.testing.assert_frame_equal(after,collect(reversed(extra),models),check_exact=True)
    both = t.pack(pd.concat([collect(kit.items('test'),models),after],ignore_index=True))
    compare = reconcile(both)
    data = t.pack(both[both.arm.eq('JACK')])
    digests = earlier.verify_orders(data,dict(arms=['JACK']))
    SEALED.mkdir(exist_ok=True)
    name = SEALED/'targets.parquet'
    save(name,data)
    created = earlier.now()
    assert created<earlier.READY
    save(OUT/'locked.json',dict(targets=digests,created=created.isoformat(),before_open=bool(created<earlier.OPEN),
                 before_label=True,days=304,compare=compare,reverse=True,
                 components={str(name.relative_to(OUT)):sha(name)}))
    print('JACK sealed',created.isoformat(),'prior identity',compare,flush=True)


def report():
    h = read(OUT/'locked.json')
    assert all(sha(OUT/k)==v for k,v in h['components'].items())
    data = pd.read_parquet(SEALED/'targets.parquet')
    stamp = pd.Timestamp(h['created'])
    assert stamp<=earlier.now() and stamp<earlier.READY and (stamp<earlier.OPEN)==h['before_open']
    assert earlier.verify_orders(data,dict(arms=['JACK']))==h['targets']
    old = pd.read_parquet(FIRST/'test_intents.parquet',filters=[('arm','=','JACK')])
    assert h['compare']['jack']==t.compare(data[data.date.le(t.WINDOW[0])],old)
    save(OUT/'summary.json',dict(**h,files={**h['components'],'locked.json':sha(OUT/'locked.json'),
                                  'ready.json':sha(OUT/'ready.json')}))
    print('confirmed without pricing',flush=True)


if __name__=='__main__':
    stage = sys.argv[1]
    if stage=='publish':
        assert earlier.now()<earlier.READY
        deps = t.fixed.deps()+[Path(m.__file__) for m in (*t.MODULES,earlier.h,t,earlier,kit,kit.audit,jack,jack.slim)]
        steps = dict(preflight=['ready.json'],generate=['locked.json','sealed/targets.parquet'],report=['summary.json'])
        publish(Path(__file__),sys.argv[2],inputs,steps,['fragile_root_a001_report','plain_kit_a001_report',
                   'dual_lock_a001_report','plain_lock_a001_report'],deps=deps,protocol=PROTOCOL)
    else:
        dict(preflight=preflight,generate=generate,report=report)[stage]()

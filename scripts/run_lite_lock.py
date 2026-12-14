"""Late PLAIN6 identity lock. No December 14 prices and no counterfactual pre-open claim."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

import continuation_account as audit
import run_december_lock as prior
import run_lite_guard as lite
from hybrid_persistent import O, ROOT, OUT, sha, read, save, publish

t = prior.t
PROTOCOL = ROOT/'docs/research_20261214_lite_lock_protocol.md'
FIRST = audit.run('lite_guard')
EXTRA = audit.run('dual_lock')/'sealed/extension.json'
PRICES = audit.run('q1_december')
DEST = OUT/'sealed/targets.parquet'
PLANS = dict(arms=['PLAIN6'])


def inputs():
    if not prior.OPEN <= prior.now() < prior.READY:
        raise RuntimeError('outside the stated post-open, pre-label window')
    paths = lite.inputs()
    paths += audit.signed('lite_guard',['test_intents.parquet','test_lock.json','test_scenarios.parquet'])
    gate = read(FIRST/'summary.json')
    assert gate['full']==gate['selected']==['PLAIN6']
    paths += audit.signed('dual_lock',['locked.json'])
    lock = read(EXTRA.parents[1]/'summary.json')
    k = str(EXTRA.relative_to(EXTRA.parents[1]))
    assert sha(EXTRA)==lock['files'][k]==lock['components'][k]
    paths += [EXTRA]+audit.signed('q1_december',data=True)
    modules = [lite,lite.trial,lite.risk,lite.risk.marks,lite.risk.limits,lite.root,lite.six,lite.parent]
    for module in modules:
        p = Path(module.__file__)
        frozen = FIRST/'source'/p.name
        assert sha(frozen)==sha(p)==read(FIRST/'manifest.json')['files'][str(frozen)]
        paths.append(frozen)
    return paths + [ROOT/f'docs/research_20261214_{k}_results.md' for k in ('dual_lock','lite_guard')]


def preflight():
    paths = inputs()
    ex = read(EXTRA)
    assert [item['market']['date'] for item in ex]==t.WINDOW[1:].strftime('%Y-%m-%d').tolist()
    assert max(pd.read_parquet(PRICES/'raw.parquet',columns=['date']).date)==t.CLOSE
    save(OUT/'ready.json',dict(inputs=len(paths),roster=PLANS['arms'],later=sha(EXTRA),prior=sha(FIRST/'summary.json')))


def close_panel(end):
    marks = lite.risk.marks
    old = marks.RAW,marks.HFQ
    try:
        marks.RAW,marks.HFQ = PRICES/'raw.parquet',PRICES/'hfq.parquet'
        return lite.risk.close_panel(t.WINDOW[1],end)
    finally:
        marks.RAW,marks.HFQ = old


def extended(item, prices, models):
    market = {k:item['market'][k] for k in ('date','active','trend','b0','p6')}
    shock = lite.losses(prices,market)
    request = dict(version='six/1',market=market,features=item['features'],shock=shock)
    v = lite.six.step(request,models)
    assert v['active'] and shock['through']<=v['date']
    assert shock['sessions']==item['shock']['sessions']
    np.testing.assert_allclose(shock['long'],item['shock']['long'],rtol=0.,atol=1.e-12)
    return v['targets']['PLAIN6']


def initial(frame):
    old = pd.read_parquet(FIRST/'test_intents.parquet',filters=[('arm','=','PLAIN6')])
    return t.compare(frame[frame.date.le(t.WINDOW[0])],old)


def generate():
    assert prior.OPEN<=prior.now()<prior.READY
    events = read(EXTRA)
    panels = close_panel(t.CLOSE)
    models = lite.root.weights(lite.KIT/'weights')
    records = []
    def append(day, positions):
        for x in positions:
            records.append((day,'PLAIN6',x['side'],x['symbol'],x['weight']))
    for facts, rows in lite.build('test',True):
        append(facts['date'],rows)
    assert len({row[0] for row in records})==295
    front = {event['market']['date']:extended(event,panels,models) for event in events}
    for event in reversed(events):
        key = event['market']['date']
        d = pd.Timestamp(key)
        assert front[key]==extended(event,close_panel(d),models)
        append(d,front[key])
    frame = t.pack(pd.DataFrame(records,columns=t.KEY+['target']))
    error = initial(frame)
    digest = prior.verify_orders(frame, PLANS)
    DEST.parent.mkdir(exist_ok=True)
    save(DEST,frame)
    stamp = prior.now()
    assert prior.OPEN<=stamp<prior.READY
    save(OUT/'locked.json',dict(targets=digest,created=stamp.isoformat(),before_open=False,before_label=True,
            days=304,prior_error=error,prefixes=len(front),components={str(DEST.relative_to(OUT)):sha(DEST)}))
    print('sealed after open, prior error',error,'as of',stamp.isoformat(),flush=True)


def report():
    obj = read(OUT/'locked.json')
    assert prior.OPEN<=pd.Timestamp(obj['created'])<prior.READY
    assert pd.Timestamp(obj['created'])<=prior.now() and not obj['before_open']
    assert sha(DEST)==obj['components'][str(DEST.relative_to(OUT))]
    data = pd.read_parquet(DEST)
    assert obj['targets']==prior.verify_orders(data,PLANS) and obj['prior_error']==initial(data)
    files = {**obj['components'],**{key:sha(OUT/key) for key in ('ready.json','locked.json')}}
    save(OUT/'summary.json',dict(**obj,files=files))
    print('verified 304 weekly targets without repricing',flush=True)


if __name__=='__main__':
    what = sys.argv[1]
    if what=='publish':
        paths = t.fixed.deps()+lite.DEPS+[Path(m.__file__) for m in (
            *t.MODULES,prior.h,t,prior,lite,lite.trial,audit)]
        steps = dict(preflight=['ready.json'],generate=['locked.json','sealed/targets.parquet'],report=['summary.json'])
        publish(Path(__file__),sys.argv[2],inputs,steps,['lite_guard_a001_report','root_kit_a001_report',
                'dual_lock_a001_report','q1_december_a001_verify'],deps=list(dict.fromkeys(paths)),protocol=PROTOCOL)
    else:
        dict(preflight=preflight,generate=generate,report=report)[what]()

"""A one-week ROOT strategy with no price-forecast or account-state input."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

import root_plain as plain
import run_sync_guard as ancestor
from hybrid_persistent import ROOT,O,OUT,read,sha,save

common,core = ancestor.common,plain.core
PROTOCOL = ROOT/'docs/research_20261214_plain_guard_protocol.md'
PATHS = O/'path_guard_v1/a001'
ARMS = plain.ARMS
PAIRS = [(k,'PULSE') for k in ARMS if k!='PULSE']+[('SPLIT','UNION')]
REFS = dict(common.REFS,XBUDGET=common.PORT,MONTH=PATHS)
NEEDS = ancestor.NEEDS+['path_guard_a001_report']
DEPS = ancestor.DEPS+[Path(m.__file__) for m in (ancestor,plain,plain.depth)]


def inputs():
    paths = ancestor.inputs()
    paths += common.signed('path_guard',PATHS,[f'{p}_{n}.parquet' for p in common.PHASES
                                   for n in ('intents','allocation','weekly','scenarios')])
    ref = read(PATHS/'manifest.json')['files']
    source = PATHS/'source/remaining_loss.py'
    assert sha(Path(plain.depth.__file__))==sha(source)==ref[str(source)]
    return paths+[source,ROOT/'docs/research_20261214_path_guard_results.md']


def requests(phase):
    p = ancestor.KIT/f'{phase}.npz'
    assert sha(p)==read(ancestor.KIT/'summary.json')['files'][p.name]
    with np.load(p,allow_pickle=False) as z:
        data = json.loads(z['observations'].tobytes())
        vectors = {k:z[f'x{k}'] for k in core.MEMBERS}
    assert len(data)==common.PHASES[phase]
    j = 0
    for case in data:
        item = plain.project(case)
        if item['market']['active']:
            item['features'].update({f'x{k}':v[j].tolist() for k,v in vectors.items()})
            j += 1
        yield item
    assert all(len(v)==j for v in vectors.values())


def collect(phase,arms):
    models = core.load_models(ancestor.KIT/'weights')
    roster,plans,orders = {},[],{}
    for case in requests(phase):
        current = plain.step(case,models)
        day = pd.Timestamp(current['date'])
        if not current['active']:
            assert all(not q for q in current['targets'].values())
            continue
        f = current['facts']
        m = plain.validate(case)[1]
        roster[day] = core.policy.sleeves(m,'BUDGET')[:2]
        direction = current['decision']['choose_long']
        for arm in arms:
            h = f['protect'][arm]
            rows = current['targets'][arm]
            orders[day,arm] = core.positions(rows)
            plans.append(dict(date=day,arm=arm,main_long=direction,score=current['decision']['score'],
                    through=f['through'],slow_signed=f['slow_signed'],floor=0.,hedge=h,
                    d5=f['five']['raw'],q5=f['five']['threshold'],d20=f['twenty']['raw'],
                    q20=f['twenty']['threshold'],loss=f['depth']['observed'],cap=f['depth']['limit'],
                    pulse=f['protect']['PULSE'],depth=f['protect']['DEPTH']))
    return pd.DataFrame(plans),roster,orders


def design(phase,arms):
    assert 'PULSE' in arms
    plans,roster,orders = collect(phase,arms)
    # From here on, controls may be read. All decisions were already made.
    _,controls = common.observation(phase)
    signals = plans[plans.arm.eq('PULSE')].set_index('date')
    assert signals.index.equals(controls.index)
    np.testing.assert_array_equal(signals.main_long,controls.choose_long)
    plans['trend_hedge'] = plans.date.map(controls.hedge)
    data = common.assemble(phase,arms,roster,controls,plans)
    for k in ('allocation','intents'):
        frames = [data[k]]
        for arm in ('XBUDGET','MONTH'):
            q = pd.read_parquet(REFS[arm]/f'{phase}_{k}.parquet',filters=[('arm','=',arm)])
            assert len(q)>0
            frames.append(q)
        assert all(set(a.columns)==set(frames[0].columns) for a in frames)
        data[k] = pd.concat(frames,ignore_index=True)
    x = data['intents']
    for (day,arm),g in x[x.arm.isin(arms)].groupby(['date','arm']):
        compare = {(r.side,r.symbol):r.target for r in g.itertuples()}
        received = orders.pop((day,arm))
        assert received.keys()==compare.keys() and len(compare)==len(g)
        assert max(abs(compare[k]-v) for k,v in received.items())<1.e-12
    assert not orders
    return data


def diagnose(arms,frames,ledger):
    proof = common.diagnose(arms,frames,ledger)
    phase = 'validation' if ledger.date.nunique()==153 else 'test'
    for label,q,key in [('weekly',ledger,['date','fee']),('intents',frames['intents'],['date','symbol','side'])]:
        reference = pd.read_parquet(ancestor.OLD/f'{phase}_{label}.parquet')
        names = common.book.CHECKS if label=='weekly' else ['target']
        def m(frame,arm):
            sub = frame[frame.arm.eq(arm)]
            if label=='intents':
                sub = sub[sub.target>1.e-12]
            return sub.set_index(key,verify_integrity=True)[names].sort_index()
        a,b = m(q,'PULSE'),m(reference,'BOTH')
        assert a.index.equals(b.index)
        gap = float(np.abs(a.to_numpy()-b.to_numpy()).max())
        assert gap<1.e-12
        proof['PULSE'][label+'_error'] = gap
    for k,s in frames['scenarios'].groupby('arm'):
        for f,_ in common.book.COSTS:
            w = ledger[ledger.fee.eq(f)].pivot(index='date',columns='arm',values='net')
            for reference in ('MONTH','XBUDGET','PULSE'):
                proof[k][str(f)][reference] = float((w[k]-w[reference]).mean()*1.e4)
        a,b = s.pulse.gt(1.e-12),s.depth.gt(1.e-12)
        proof[k].update(both=int((a&b).sum()),either=int((a|b).sum()),capped=int(s.hedge.ge(.25-1.e-12).sum()))
    return proof


def preflight():
    inputs()
    cases = []
    for r in requests('validation'):
        if r['market']['active']:
            cases.append(r)
        if len(cases)==8:
            break
    models = core.load_models(ancestor.KIT/'weights')
    expected = [plain.step(o,models) for o in cases]
    assert expected==list(reversed([plain.step(q,models) for q in reversed(cases)]))
    x = cases[0]
    assert plain.project(dict(x,previous=7,market=dict(x['market'],forecasts=None,old_long=True)))==x
    try:
        plain.step(dict(x,previous=None),models)
    except ValueError:
        pass
    else:
        raise AssertionError('state admitted')
    save(OUT/'ready.json',dict(arms=ARMS,reverse=True,stateless=True,price_cutoff=True))


if __name__=='__main__':
    common.trial.run(sys.modules[__name__])

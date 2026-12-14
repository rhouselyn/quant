"""Bounded replication of a prior rule and a single new ROOT protection design."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

import root_guard_inputs as common
import root_two_window as strategy
import risk_decision as older
from hybrid_persistent import ROOT,O,OUT,save,sha,read

PROTOCOL = ROOT/'docs/research_20261214_sync_guard_protocol.md'
ARMS = strategy.RULES
PAIRS = [('XBOTH','XSYNC')]
REFS = common.REFS
NEEDS = common.NEEDS+['root_kit_a001_report','risk_release_a001_report']
KIT = O/'root_kit_v1/a001'
OLD = O/'risk_release_v1/a001'
core = strategy.core
MODULES = (strategy,core,core.policy,core.head,older,older.core)
DEPS = list(dict.fromkeys(common.DEPS+[Path(m.__file__) for m in MODULES]))


def inputs():
    paths = common.inputs()
    paths += common.signed('root_kit',KIT,[f'{p}.npz' for p in common.PHASES])
    paths += common.signed('risk_release',OLD,[f'{p}_{name}.parquet' for p in common.PHASES
                           for name in ('weekly','intents','scenarios')])
    assert read(OLD/'summary.json')['full']==['BOTH']
    identity = read(KIT/'manifest.json')['files']
    for m in MODULES[1:]:
        src = KIT/'source'/Path(m.__file__).name
        assert sha(Path(m.__file__))==sha(src)==identity[str(src)]
        paths.append(src)
    ref = read(KIT/'summary.json')['files']
    for k in ('index','s42','s43','s44'):
        p = KIT/'weights'/(k+'.json')
        assert sha(p)==ref[str(p.relative_to(KIT))]
        paths.append(p)
    return paths+[ROOT/'docs/research_20261214_root_kit_results.md',
                  ROOT/'docs/research_20261214_risk_release_results.md']


def cases(phase,limit=None):
    loc = KIT/f'{phase}.npz'
    assert sha(loc)==read(KIT/'summary.json')['files'][loc.name]
    with np.load(loc,allow_pickle=False) as f:
        arr = {s:f[f'x{s}'] for s in core.MEMBERS}
        obs = json.loads(f['observations'].tobytes())
    assert len(obs)==common.PHASES[phase]
    advance,previous = 0,None
    params = core.load_models(KIT/'weights')
    for item in obs[:limit]:
        if item['market']['active']:
            item['features'].update({f'x{s}':arr[s][advance].tolist() for s in core.MEMBERS})
            advance += 1
        request = dict(version=core.VERSION,previous=previous,**item)
        ans = strategy.step(request,params)
        previous = ans['next_state']
        yield request,ans
    if limit is None:
        assert all(len(x)==advance for x in arr.values())


def simulate(phase,arms,limit=None):
    legs,orders,data,controls = {},{},[],[]
    for request,res in cases(phase,limit):
        day = pd.Timestamp(res['date'])
        if not res['active']:
            assert all(not g for g in res['targets'].values())
            continue
        f,t = res['facts'],res['two_window']
        a,b = t['five'],t['twenty']
        assert res['decision']['choose_long']==f['choose_long']
        assert day not in legs
        market = core.policy.Market.pretrade(request['market'])
        legs[day] = core.policy.sleeves(market,'BUDGET')[:2]
        controls.append(dict(date=day,choose_long=f['choose_long'],floor=t['floor'],hedge=b['required']))
        for arm in arms:
            h = t[arm]
            original = 0. if arm=='XBOTH' else t['floor']
            key = 'net' if arm=='XBOTH' else 'required'
            raw = arm=='XBOTH'
            values = core.positions(res['targets'][arm])
            assert abs(sum(w for (s,_),w in values.items() if (s>0)!=f['choose_long'])-h)<1.e-12
            orders[day,arm] = values
            data.append(dict(date=day,arm=arm,through=f['through'],score=f['score'],main_long=f['choose_long'],
                     slow_signed=t['slow'],floor=original,hedge=h,trend_hedge=f['full_guard'],
                     h5=a[key],h20=b[key],d5=a['raw' if raw else 'observed'],d20=b['raw' if raw else 'observed'],
                     q5=a['threshold' if raw else 'cap'],q20=b['threshold' if raw else 'cap']))
    return legs,pd.DataFrame(controls).set_index('date'),pd.DataFrame(data),orders


def design(phase,arms):
    legs,z,scenarios,orders = simulate(phase,arms)
    out = common.assemble(phase,arms,legs,z,scenarios)
    x = out['intents']
    selected = x[x.arm.isin(arms)]
    for (day,arm),frame in selected.groupby(['date','arm']):
        signed = {(int(r.side),r.symbol):r.target for r in frame.itertuples()}
        local = orders.pop((day,arm))
        assert len(frame)==len(local) and local.keys()==signed.keys()
        assert max(abs(v-signed[k]) for k,v in local.items())<1.e-12
    assert not orders
    return out


def diagnose(arms,frames,w):
    # Only after the target lock and full settlement, read the old-head comparison data.
    info = common.diagnose(arms,frames,w)
    phase = 'validation' if w.date.nunique()==153 else 'test'
    for k,u in frames['scenarios'].groupby('arm'):
        info[k]['retained'] = int((u.hedge-u.floor>1.e-12).sum())
        info[k]['released'] = int((u.h20-u.hedge>1.e-12).sum())
        info[k]['stopped'] = int(((u.h20-u.floor>1.e-12)&(u.hedge-u.floor<=1.e-12)).sum())
    if 'XBOTH' in arms:
        tests = {}
        compare = [('weekly',w,['date','fee'],common.book.CHECKS),
                   ('intents',frames['intents'],['date','side','symbol'],['target']),
                   ('scenarios',frames['scenarios'],['date'],['hedge','h20','d20','q20','d5','q5'])]
        for name,table,idx,cols in compare:
            old = pd.read_parquet(OLD/f'{phase}_{name}.parquet')
            def mat(df,arm):
                q = df[df.arm.eq(arm)]
                if name=='intents':
                    q = q[q.target>1.e-12]
                return q.set_index(idx,verify_integrity=True).sort_index()[cols]
            a,b = mat(old,'BOTH'),mat(table,'XBOTH')
            assert a.index.equals(b.index) and len(a)>0
            gap = float(np.max(np.abs(a.to_numpy()-b.to_numpy())))
            assert gap<1.e-12,(name,gap)
            tests[name] = dict(rows=len(a),error=gap)
        info['XBOTH']['identity'] = tests
    return info


def preflight():
    inputs()
    a = np.r_[np.full(252,.01),np.full(15,.06),np.full(5,-.03)]
    u = strategy.protection(a,-a,.01,-.5)
    assert u['XBOTH']==0. and u['XSYNC']==.01 and u['twenty']['net']==.25
    _,z,q,orders = simulate('validation',ARMS,42)
    _,_,early,prior = simulate('validation',ARMS,25)
    pd.testing.assert_frame_equal(early,q.iloc[:len(early)],check_exact=True)
    assert all(orders[k]==v for k,v in prior.items()) and len(z)==29
    save(OUT/'ready.json',dict(arms=ARMS,prefix=True,cases=len(orders),independent=True))


if __name__=='__main__':
    common.trial.run(sys.modules[__name__])

"""Use current unrecovered losses instead of the sum of historical negative days."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

import root_guard_inputs as common
import remaining_loss as formula
import risk_decision as risk
from hybrid_persistent import ROOT,O,OUT,save,read

PROTOCOL = ROOT/'docs/research_20261214_path_guard_protocol.md'
ARMS = ('MONTH','WEEK','BOTH')
PAIRS = [('MONTH','BOTH'),('WEEK','MONTH')]
REFS = common.REFS
NEEDS = common.NEEDS+['root_kit_a001_report']
DEPS = common.DEPS+[Path(formula.__file__),Path(risk.__file__)]
KIT = O/'root_kit_v1/a001'
diagnose = common.diagnose


def inputs():
    files = common.inputs()+common.signed('root_kit',KIT,[f'{p}.npz' for p in common.PHASES])
    q = read(KIT/'summary.json')['reports']
    assert all(z['total']==6*common.PHASES[p] and z['score']<4.e-6 and z['ref']<=1.e-12 for p,z in q.items())
    return files+[ROOT/'docs/research_20261214_root_kit_results.md',
                  ROOT/'docs/research_20261214_vote_guard_protocol.md']


def read_shocks(phase):
    with np.load(KIT/f'{phase}.npz',allow_pickle=False) as f:
        series = json.loads(f['observations'].tobytes())
    assert len(series)==common.PHASES[phase]
    q = {}
    for row in series:
        if row['market']['active']:
            v = row['shock']
            assert row['market']['date']==v['date'] and v['through']<=v['date']
            assert v['sessions']==sorted(set(v['sessions'])) and len(v['sessions'])==272
            assert v['sessions'][-1]==v['through']
            q[pd.Timestamp(v['date'])] = v
    return q


def simulate(arms,z,shocks):
    assert z.index.tolist()==list(shocks)
    rows = []
    for day,q in z.iterrows():
        market = shocks[day]
        a,b = market['long'],market['short']
        if not q.choose_long:
            a,b = b,a
        slow = q.slow*(1. if q.choose_long else -1.)
        ref = risk.compute(a,b,q.floor,slow,'TREND')
        np.testing.assert_allclose([ref['hedge'],ref['observed'],ref['ceiling']],
                                   [q.hedge,q.rms,q.limit],rtol=0.,atol=1.e-12)
        for width,which in [(20,('MONTH','BOTH')),(5,('WEEK',))]:
            methods = [k for k in which if k in arms]
            if not methods:
                continue
            plan = formula.schedule(a,b,q.floor,slow,width)
            for arm in methods:
                hedge = min(q.hedge,plan['hedge']) if arm=='BOTH' else plan['hedge']
                assert q.floor<=hedge<=.25
                loss = (1.-hedge)*np.asarray(a[-width:])+hedge*np.asarray(b[-width:])
                nav = np.r_[1.,np.cumprod(1.-loss)]
                after = 1.-nav[-1]/nav.max()
                if arm!='BOTH':
                    assert abs(after-plan['after'])<1.e-12
                rows.append(dict(arm=arm,date=day,main_long=q.choose_long,floor=q.floor,
                         trend_hedge=q.hedge,slow=slow,first=market['sessions'][-width],
                         through=market['through'],observed=plan['observed'],limit=plan['limit'],
                         unrestricted=plan['hedge'],reason=plan['reason'],hedge=hedge,after=after))
    return pd.DataFrame(rows)


def design(phase,arms):
    legs,z = common.observation(phase)
    plans = simulate(arms,z,read_shocks(phase))
    return common.assemble(phase,arms,legs,z,plans)


def preflight():
    inputs()
    legs,z = common.observation('validation')
    shocks = read_shocks('validation')
    plans = simulate(ARMS,z,shocks)
    partial = simulate(ARMS,z.iloc[:47],{k:shocks[k] for k in z.index[:47]})
    pd.testing.assert_frame_equal(plans.iloc[:len(partial)],partial,check_exact=True)
    common.assemble('validation',ARMS,legs,z,plans)
    a,b = np.zeros(272),np.zeros(272)
    a[-1],b[-1] = .04,-.16
    assert formula.schedule(a,b,.03,-1.,20)['hedge']==.20
    assert formula.drawdown([.10,-.20])==0.
    save(OUT/'ready.json',dict(arms=ARMS,decisions=len(plans),prefix=True,inputs=True))


if __name__=='__main__':
    common.trial.run(sys.modules[__name__])

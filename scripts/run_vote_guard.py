"""Limited portfolio change, never a vote on the whole account direction."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

import adaptive_members as clock
import root_guard_inputs as common
from hybrid_persistent import ROOT,O,OUT,save

PROTOCOL = ROOT/'docs/research_20261214_vote_guard_protocol.md'
VOTES = O/'online_steps_v1/a002'
ARMS = ('EQUAL','W5','M1','W4','W1')
PAIRS = [(a,'EQUAL') for a in ARMS[1:]]
REFS = common.REFS
NEEDS = common.NEEDS+['online_steps_a002_report']
DEPS = common.DEPS+[Path(clock.__file__)]
diagnose = common.diagnose


def inputs():
    return (common.inputs()+common.signed('online_steps',VOTES,
          [f'{p}_{name}.parquet' for p in common.PHASES for name in ('evidence','scenarios')])+
          [ROOT/'docs/research_20261214_online_steps_results.md'])


def fraction(past,outcome,today,positive):
    if (past.shape!=(len(outcome),300) or today.shape!=(300,) or not np.isin(outcome,[0.,1.]).all()
            or not all(np.isfinite(x).all() and np.min(x,initial=0.)>=0. and np.max(x,initial=1.)<=1.
                       for x in (past,today))):
        raise ValueError('unexpected direction evidence')
    v = np.exp(-2.*np.square(past-outcome[:,None]).sum(0))
    v /= v.sum()
    opposite = (today>.5)!=bool(positive)
    return float(np.clip(v[opposite].sum(),0.,1.)),v


def schedule(phase,arms,z):
    raw = pd.concat([pd.read_parquet(VOTES/f'{key}_evidence.parquet') for key in
                (('validation',) if phase=='validation' else ('validation','test'))])
    raw = raw.set_index('date',verify_integrity=True)
    assert raw.index.is_monotonic_increasing and raw.ready.is_monotonic_increasing
    assert (raw.ready>=raw.published).all() and (raw.ready>=raw.exit.dt.normalize()+pd.Timedelta(hours=18)).all()
    truth = raw.winner.to_numpy()
    assert np.isfinite(truth).sum()==raw.active.sum()
    p = np.array([json.loads(v) if v else [np.nan]*300 for v in raw.probabilities])
    ref = pd.read_parquet(VOTES/f'{phase}_scenarios.parquet').set_index(['arm','date'])
    choices = []
    for k in arms:
        windows = clock.windows(raw,k) if k!='EQUAL' else [np.array([],dtype=int) for _ in raw.index]
        for day,obs in z.iterrows():
            idx = raw.index.get_loc(day)
            t = raw.decision.iloc[idx]
            use = windows[idx]
            assert raw.active.iloc[idx] and (raw.ready.iloc[use]<t).all() and (use<idx).all()
            u,v = fraction(p[use],truth[use],p[idx],obs.choose_long)
            # Recreate the admissible set from a prefix with every other label masked.
            prior = np.where((raw.ready<t).to_numpy(),truth,np.nan)
            frac,check = fraction(p[use],prior[use],p[idx],obs.choose_long)
            np.testing.assert_array_equal(v,check)
            assert u==frac
            key = 'AVG' if k=='EQUAL' else k
            if phase=='validation' or key in ('AVG','W5'):
                q = ref.loc[(key,day)]
                np.testing.assert_allclose(v,json.loads(q.weights),atol=1.e-12,rtol=0.)
                assert len(use)==q.n
            h = float(obs.floor)+u*float(obs.hedge-obs.floor)
            assert obs.floor-1.e-12<=h<=obs.hedge+1.e-12
            grouped = v.reshape(3,100).sum(1)
            choices.append(dict(date=day,arm=k,main_long=obs.choose_long,
                    floor=obs.floor,trend_hedge=obs.hedge,hedge=float(np.clip(h,0.,.25)),opposition=u,
                    n=len(use),decision=t.isoformat(),latest=raw.ready.iloc[use[-1]].isoformat() if len(use) else '',
                    effective=float(1./(v@v)),w42=grouped[0],w43=grouped[1],w44=grouped[2]))
    return pd.DataFrame(choices)


def design(phase,arms):
    legs,z = common.observation(phase)
    return common.assemble(phase,arms,legs,z,schedule(phase,arms,z))


def preflight():
    inputs()
    legs,z = common.observation('validation')
    q = schedule('validation',ARMS,z)
    first = schedule('validation',ARMS,z.iloc[:47])
    pd.testing.assert_frame_equal(first,q[q.date<=z.index[46]].reset_index(drop=True),check_exact=True)
    common.assemble('validation',ARMS,legs,z,q)
    save(OUT/'ready.json',dict(arms=ARMS,decisions=len(q),prefix=True,weights=True))


if __name__=='__main__':
    common.trial.run(sys.modules[__name__])

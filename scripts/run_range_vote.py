"""Keep the signed ROOT main leg, vary only the protection between PULSE and DEPTH."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

import root_admission as gate
import root_step_policy as policy
import matched_objectives
from hybrid_persistent import ROOT,OUT,O,publish,read,save,sha

c,fixed = gate.c,gate.fixed
SOURCE = O/'root_steps_v1/a002'
PROTOCOL = ROOT/'docs/research_20261214_range_vote_protocol.md'
RULES = dict(RANGE='FLAT',R1='W1',R4='W4',R5='W5',RM='M1')


def inputs():
    files = c.inputs()+fixed.inputs()+c.audit.signed('root_steps',[f'{p}_{f}.parquet'
                     for p in fixed.PHASES for f in ('members','scenarios')])
    manifest = read(SOURCE/'manifest.json')['files']
    for m in (policy,policy.clocks):
        old = SOURCE/'source'/Path(m.__file__).name
        assert sha(old)==manifest[str(old)]==sha(Path(m.__file__))
        files.append(old)
    return files+[ROOT/f'docs/research_20261214_{tag}_results.md' for tag in ('root_steps','plain_guard','many_root')]


def blend(pulse,depth,dissent):
    if not 0.<=min(pulse,depth)<=max(pulse,depth)<=.25 or not -1.e-12<=dissent<=1.+1.e-12:
        raise ValueError('invalid risk inputs')
    low,high = sorted([pulse,depth])
    return low+(high-low)*min(1.,max(0.,dissent))


def preflight():
    inputs()
    for a,b in ((.2,.01),(0.,.25),(.11,.11)):
        assert blend(a,b,0.)==min(a,b)
        assert abs(blend(a,b,1.)-max(a,b))<1.e-14
        assert abs(blend(a,b,.5)-.5*(a+b))<1.e-14
    save(OUT/'ready.json',dict(method=RULES,matched=sha(SOURCE/'summary.json'),paths=fixed.review.check()))


def observation(phase,panel):
    assert sha(SOURCE/'summary.json')==read(OUT/'ready.json')['matched']
    tables = []
    for p in fixed.PHASES:
        f = SOURCE/f'{p}_members.parquet'
        assert sha(f)==read(SOURCE/'summary.json')['files'][f.name]
        tables.append(pd.read_parquet(f).set_index('date'))
        if p==phase:
            break
    a = pd.concat(tables)
    assert a.index.is_monotonic_increasing and a.index.is_unique and a.ready.is_monotonic_increasing
    assert a.index[-len(panel):].equals(panel.index)
    c0 = policy.clocks.clock(c.book.Tape(pd.read_parquet(c.book.frame_path(phase)),panel.index).raw,panel.active)
    for k in ('decision','ready','active'):
        assert a[k].iloc[-len(panel):].equals(c0[k])
    prior = pd.read_parquet(SOURCE/f'{phase}_scenarios.parquet').set_index(['arm','date'],verify_integrity=True)
    scores,net = [np.array([json.loads(x) for x in a.pop(k)]) for k in ('scores','shadow')]
    assert scores.shape==net.shape==(len(a),300) and np.isfinite(net).all()
    return a,scores,net,prior


def design(phase,arms):
    panel,roster,_ = c.decode(phase)
    clock,scores,net,prior = observation(phase,panel)
    original = c.reference(phase,'scenarios').set_index('date')
    assert original.index.equals(panel.index[panel.active])
    np.testing.assert_allclose(original.hedge,(original.pulse+original.depth)*.5,atol=1.e-12,rtol=0.)
    decisions = pd.DatetimeIndex(clock.decision)
    ready = pd.DatetimeIndex(clock.ready)
    plans,rows = [],[]
    for k in arms:
        window = RULES[k]
        windows = policy.clocks.windows(clock,window) if window!='FLAT' else [()] * len(clock)
        detail = []
        for i in clock.index.get_indexer(original.index):
            day = clock.index[i]
            r = original.loc[day]
            ix = np.asarray(windows[i],int)
            assert i>=0 and (ready[ix]<decisions[i]).all()
            w = policy.weights(net,ix)
            blinded = net.copy()
            blinded[ready>=decisions[i]] = np.nan
            np.testing.assert_array_equal(policy.weights(blinded,ix),w)
            if (window,day) in prior.index:
                np.testing.assert_array_equal(w,np.array(json.loads(prior.loc[(window,day),'weights'])))
            else:
                assert phase=='test' and k=='R1'
            oppose = (scores[i]>0.)!=bool(r.main_long)
            q = w[oppose].sum()
            h = blend(r.pulse,r.depth,q)
            assert bool(r.main_long)==(r.score>0.)
            if r.slow_signed>=0.:
                assert h==0.
            detail.append(dict(arm=k,date=day,main_long=r.main_long,score=r.score,pulse=r.pulse,depth=r.depth,
                      split=r.hedge,n=len(ix),latest=ready[ix].max(),decision=decisions[i],
                      oppose=int(oppose.sum()),fraction=float(q),hedge=h,long_target=1.-h if r.main_long else h))
        z = pd.DataFrame(detail)
        z['latest'] = pd.to_datetime(z.latest,utc=True).dt.tz_convert('Asia/Shanghai').astype(clock.ready.dtype)
        share = z.set_index('date').long_target.reindex(panel.index,fill_value=0.)
        a = c.book.decision(k,panel.active,share,'tail')
        plans.append(a)
        rows.append(z)
    return c.assemble(phase,panel,roster,plans,rows)


def increment(ledger,arm,base):
    out = {}
    phase = 'test' if ledger.date.nunique()==295 else 'validation'
    for fee,_ in c.book.COSTS:
        def sub(name,n):
            w = ledger[ledger.arm.eq(name)&ledger.fee.eq(fee)].iloc[:n]
            d = pd.read_parquet(OUT/f'{phase}_{name}_{fee}.parquet')
            path = d[d.date.isin(w.date)].reset_index(drop=True)
            return c.book.metrics(w),c.audit.marks.limits(path)['dd']
        for n in ([153] if phase=='validation' else [295,255]):
            (a,x),(b,y) = sub(arm,n),sub(base,n)
            out[f'{n}_{fee}'] = dict(bp=a['bp']-b['bp'],annual_pp=100.*(a['cagr']-b['cagr']),sharpe=a['sharpe']-b['sharpe'],
                  week_saved_pp=100.*(b['dd']-a['dd']),day_saved_pp=100.*(y-x))
    eps = 1.e-10
    ok = all(q['bp']>(.5 if key=='295_10' else eps) and q['annual_pp']>eps and q['sharpe']>=-eps
          and min(q['week_saved_pp'],q['day_saved_pp'])>=-eps for key,q in out.items())
    return dict(gaps=out,passed=ok,effects=c.effects(ledger,arm,base))


def diagnostics(arm,data,ledger):
    z = data['scenarios']
    g = z[z.arm.eq(arm)]
    active = g[g.pulse.ne(g.depth)]
    report = dict(protected=int(g.hedge.gt(1.e-12).sum()),varying=len(active),
                 total=float(g.hedge.sum()),opposed=float(g.fraction.mean()),
                 over_split=increment(ledger,arm,'SPLIT'))
    if 'RANGE' in set(z.arm) and arm!='RANGE':
        report['over_equal'] = increment(ledger,arm,'RANGE')
    return report


trial = gate.Gate(RULES,design,['ready.json'],diagnostics,admit='improved',additional='RANGE')


def report():
    q = trial.collect()
    q['increment'] = [k for k in q['improved'] if all(q[p+'_diagnostics'][k]['over_split']['passed']
                                                       for p in fixed.PHASES)]
    q['dynamic'] = [k for k in q['improved'] if k!='RANGE' and 'RANGE' in q['selected'] and all(
                    q[p+'_diagnostics'][k]['over_equal']['passed'] for p in fixed.PHASES)]
    save(OUT/'summary.json',q)
    print('full',q['improved'],'versus SPLIT',q['increment'],'versus equal',q['dynamic'],flush=True)


if __name__=='__main__':
    stage = sys.argv[1]
    if stage=='publish':
        modules = (policy,policy.clocks,policy.trainer,matched_objectives)
        steps = dict(preflight=['ready.json'],**trial.steps(),report=['summary.json'])
        publish(Path(__file__),sys.argv[2],inputs,steps,[*fixed.NEEDS,'plain_guard_a001_report',
                'root_steps_a002_report','many_root_a001_report','root_kit_a001_report'],
                deps=fixed.deps()+gate.DEPS+[Path(m.__file__) for m in modules],protocol=PROTOCOL)
    elif stage in trial.steps():
        trial.execute(stage)
    else:
        dict(preflight=preflight,report=report)[stage]()

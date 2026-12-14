"""Separate original weekly attribution from a validation-gated new hedge."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

import root_fragility as f
import run_brier_switch as rule
from hybrid_persistent import ROOT,OUT,publish,read,save,sha

c,book,fixed = f.c,f.book,f.fixed
PROTOCOL = ROOT/'docs/research_20261214_fragile_root_protocol.md'
ARMS = ['JACK']


def inputs():
    paths = c.inputs()+fixed.inputs()
    paths += c.audit.signed('plain_kit',[f'{p}_panel.parquet' for p in fixed.PHASES])
    paths += c.audit.signed('plain_guard',[f'{p}_{arm}_{fee}.parquet' for p in fixed.PHASES
                                             for arm in c.REFS for fee,_ in book.COSTS])
    return paths+[ROOT/f'docs/research_20261214_{tag}_results.md' for tag in
                  ('plain_guard','plain_kit','roster_stability')]


def preflight():
    inputs()
    sample = pd.DataFrame(dict(split=[0.,.03,.14,.03],opposed=[False,True,True,True],flips=[17,20,2,3]))
    np.testing.assert_allclose(f.protection(sample),[0.,.25,.14,.06],rtol=0,atol=1.e-12)
    panel,_,_ = c.decode('validation')
    raw = f.flags('validation',panel)
    np.testing.assert_array_equal(f.protection(raw)[:75],f.protection(raw.iloc[:75]))
    save(OUT/'ready.json',dict(paths=fixed.review.check(),prefix=True,arms=ARMS))


def chosen():
    choice = read(OUT/'choice.json')
    assert all(sha(OUT/n)==h for n,h in choice['files'].items())
    check = rule.decision('validation','JACK',read(OUT/'validation.json'))
    assert choice['selected']==(ARMS if check['compatible'] else [])
    return choice['selected']


def plan(phase):
    if phase=='validation' or chosen():
        fixed.seal(phase,ARMS,f.design(phase,ARMS))
    else:
        save(OUT/f'{phase}_lock.json',dict(skipped=True))


def settle(phase):
    if phase=='test' and not chosen():
        assert read(OUT/'test_lock.json')['skipped']
        save(OUT/'test.json',dict(skipped=True))
        return
    arms,data = fixed.check_lock(phase,f.design)
    pairs = [(k,b) for k in ('JACK','MATCH_JACK') for b in c.REFS]+[('JACK','MATCH_JACK')]
    result = fixed.replay(phase,data,c.REFS,pairs)
    old = pd.read_parquet(OUT/f'{phase}_weekly.parquet')
    gap = c.incremental(phase,result,'JACK','SPLIT')
    passed = gap['passed'] and all(min(r['week_saved_pp'],r['day_saved_pp'])>=-1.e-10
                                  for r in gap['gaps'].values())
    tests = rule.decision(phase,'JACK',result)
    result['verdict'] = dict(JACK=dict(**tests,increment=passed,vs_split=gap))
    z = data['scenarios']
    result['diagnostics'] = dict(extra=int(((z.hedge-z.split)>1.e-12).sum()),
                            added=float((z.hedge-z.split).sum()),delta=c.effects(old,'JACK','SPLIT'))
    save(OUT/f'{phase}.json',result)
    if phase=='validation':
        files = ['validation_lock.json','validation.json','validation_weekly.parquet']
        save(OUT/'choice.json',dict(selected=ARMS if tests['compatible'] else [],
                                      files={k:sha(OUT/k) for k in files}))
        print('selected',chosen(),flush=True)


def report():
    selected = chosen()
    phases = fixed.PHASES if selected else ('validation',)
    if not selected:
        assert read(OUT/'test.json')['skipped'] and not (OUT/'test_weekly.parquet').exists()
    data = fixed.gather(phases)
    for p in phases:
        for k in ('verdict','diagnostics'):
            data[p+'_'+k] = read(OUT/f'{p}.json')[k]
    for p in fixed.PHASES:
        data[p+'_audit'] = read(OUT/f'{p}_audit.json')
    data['selected'] = selected
    for k in ('compatible','improved','increment'):
        data[k] = [a for a in selected if all(data[p+'_verdict'][a][k] for p in phases)]
    save(OUT/'summary.json',data)
    print('compatible',data['compatible'],'improved',data['improved'],'increment',data['increment'],flush=True)


if __name__=='__main__':
    stage = sys.argv[1]
    if stage=='publish':
        steps = dict(preflight=['ready.json'])
        for p in fixed.PHASES:
            steps[f'plan_{p}'] = [f'{p}_lock.json']
            steps[f'settle_{p}'] = [f'{p}.json']
            if p=='validation':
                steps[f'settle_{p}'].extend(['choice.json','validation_weekly.parquet'])
        for p in fixed.PHASES:
            steps[f'audit_{p}'] = [f'{p}_audit.json',*[f'{p}_{k}.parquet' for k in ('groups','loss','flips')]]
        steps['report'] = ['summary.json']
        publish(Path(__file__),sys.argv[2],inputs,steps,[*fixed.NEEDS,'plain_guard_a001_report',
                    'plain_kit_a001_report','root_kit_a001_report','roster_stability_a001_report'],
                deps=fixed.deps()+[Path(m.__file__) for m in (rule,rule.model,f,c,c.slim,c.audit)],protocol=PROTOCOL)
    elif '_' in stage:
        action,p = stage.split('_')
        dict(plan=plan,settle=settle,audit=f.attribution)[action](p)
    else:
        dict(preflight=preflight,report=report)[stage]()

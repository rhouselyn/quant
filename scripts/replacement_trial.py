"""Seal validation decisions before pricing and restrict history to qualifying replacements."""
from itertools import combinations

import numpy as np
import pandas as pd

import hybrid_portfolio as book
import hybrid_scenarios as fixed
from hybrid_persistent import OUT,read,save,sha
from run_brier_switch import decision,REFS


def design(phase,arms,infer):
    r,a = book.roster(phase)
    days = a.index[a]
    scenes = infer(phase,days,arms)
    assert set(scenes.arm)==set(arms)
    plans = []
    for k in arms:
        h = scenes[scenes.arm==k].set_index('date')
        assert days.equals(h.index)
        q = h['long_target']
        assert np.isfinite(q).all() and q.between(0.,1.).all()
        actual = book.decision(k,a,q.reindex(a.index,fill_value=0.))
        match = book.decision('MATCH_'+k,a,q.mean())
        assert abs(actual.long_target.sum()-match.long_target.sum())<1.e-10
        plans.extend([actual,match])
    control = fixed.controls(phase)[0]
    alloc = pd.concat([control[control.arm.isin(REFS)],*plans],ignore_index=True)
    orders = [book.orders(r,v).assign(arm=k) for k,v in alloc.groupby('arm',sort=False)]
    return dict(allocation=alloc,intents=pd.concat(orders,ignore_index=True),scenarios=scenes)


class Trial:
    def __init__(self,arms,infer,fit_files):
        self.arms = list(arms)
        self.fit_files = list(fit_files)
        self.infer = infer

    def selected(self):
        choice = read(OUT/'choice.json')
        assert all(sha(OUT/f)==h for f,h in choice['files'].items())
        val = read(OUT/'validation.json')
        assert [k for k in self.arms if decision('validation',k,val)['compatible']]==choice['selected']
        return choice['selected']

    def plan(self,phase):
        arms = self.arms if phase=='validation' else self.selected()
        if arms:
            fixed.seal(phase,arms,design(phase,arms,self.infer))
        else:
            save(OUT/'test_lock.json',dict(skipped=True))

    def settle(self,phase):
        eligible = self.arms if phase=='validation' else self.selected()
        if not eligible:
            assert phase=='test' and read(OUT/'test_lock.json')['skipped']
            save(OUT/'test.json',dict(skipped=True))
            return
        arms,data = fixed.check_lock(phase,lambda p,a:design(p,a,self.infer))
        assert list(arms)==eligible
        pairs = [(k,v) for a in arms for k in (a,'MATCH_'+a) for v in REFS]
        pairs.extend((a,'MATCH_'+a) for a in arms)
        pairs.extend(combinations(arms,2))
        res = fixed.replay(phase,data,REFS,pairs)
        actual = data['allocation'].pivot(index='date',columns='arm',values='long_target')
        res['diagnostics'] = {}
        for k in arms:
            z = data['scenarios']
            z = z[z.arm==k]
            different = (actual[k]-actual.BASE).abs().gt(1.e-12)
            res['diagnostics'][k] = dict(long=float(z.long_target.sum()),short=float((1-z.long_target).sum()),
                disagreement=int(different.sum()),min_abs=float(z.score.abs().min()),
                blended=int(((z.long_target>0)&(z.long_target<1)).sum()))
        res['verdict'] = {k:decision(phase,k,res) for k in arms}
        save(OUT/f'{phase}.json',res)
        if phase=='validation':
            arms = [k for k in self.arms if res['verdict'][k]['compatible']]
            files = ['validation.json','validation_lock.json','validation_weekly.parquet',*self.fit_files]
            save(OUT/'choice.json',dict(selected=arms,files={f:sha(OUT/f) for f in files}))
            print('validation passed',arms,flush=True)

    def report(self,heads):
        selected = self.selected()
        phases = fixed.PHASES if selected else ('validation',)
        if not selected:
            assert read(OUT/'test.json')['skipped'] and not (OUT/'test_weekly.parquet').exists()
        data = fixed.gather(phases)
        for phase in phases:
            obj = read(OUT/f'{phase}.json')
            for key in ('verdict','diagnostics'):
                data[phase+'_'+key] = obj[key]
        data.update(heads=heads,selected=selected)
        for verdict in ('compatible','improved'):
            data[verdict] = [k for k in selected if all(data[p+'_verdict'][k][verdict] for p in phases)]
        data['primary'] = next(iter(data['compatible']),None)
        save(OUT/'summary.json',data)
        print('compatible',data['compatible'],'improved',data['improved'],flush=True)


STEPS = dict(plan=['validation_lock.json','validation_allocation.parquet','validation_intents.parquet',
                   'validation_scenarios.parquet'],
             validation=['validation.json','choice.json','validation_weekly.parquet',
                         'validation_intervals.parquet','validation_years.parquet'],
             conditional=['test_lock.json'],history=['test.json'],report=['summary.json'])

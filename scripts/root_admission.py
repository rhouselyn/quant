"""Shared validation gate for signed, static ROOT portfolio research variants."""
from pathlib import Path

import pandas as pd

import run_brier_switch as rule
import root_choices as c
from hybrid_persistent import OUT,read,save,sha

fixed = c.fixed
DEPS = [Path(m.__file__) for m in (rule,rule.model,c,c.audit,c.slim)]+[Path(__file__)]


class Gate:
    def __init__(self,names,design,proof,diagnose=None,refs=None,against='SPLIT',
                 *,admit='compatible',additional=None):
        if admit not in ('compatible','improved'):
            raise ValueError('unknown admission threshold')
        self.admit = admit
        self.additional = additional
        self.names = list(names)
        self.design = design
        self.diagnose = diagnose
        self.refs = refs or c.REFS
        self.against = against
        self.proof = list(proof)

    def steps(self):
        return dict(plan=['validation_lock.json','validation_intents.parquet','validation_allocation.parquet',
                          'validation_scenarios.parquet'],validation=['choice.json','validation.json',
                          'validation_weekly.parquet','validation_years.parquet','validation_intervals.parquet'],
                    conditional=['test_lock.json'],history=['test.json'])

    def chosen(self):
        lock = read(OUT/'choice.json')
        assert all(sha(OUT/k)==v for k,v in lock['files'].items())
        validation = read(OUT/'validation.json')
        assert lock['selected']==[k for k in self.names if rule.decision('validation',k,validation)[self.admit]]
        return lock['selected']

    def plan(self,phase):
        arms = self.names if phase=='validation' else self.chosen()
        if arms:
            fixed.seal(phase,arms,self.design(phase,arms))
        else:
            save(OUT/'test_lock.json',dict(skipped=True))

    def settle(self,phase):
        valid = self.names if phase=='validation' else self.chosen()
        if not valid:
            assert phase=='test' and read(OUT/'test_lock.json')['skipped']
            save(OUT/'test.json',dict(skipped=True))
            return
        arms,data = fixed.check_lock(phase,self.design)
        assert arms==valid
        pairs = [(k,v) for a in arms for k in (a,'MATCH_'+a) for v in self.refs]+[(a,'MATCH_'+a) for a in arms]
        if self.additional and self.additional in arms:
            pairs.extend((a,self.additional) for a in arms if a!=self.additional)
        result = fixed.replay(phase,data,self.refs,pairs)
        ledger = pd.read_parquet(OUT/f'{phase}_weekly.parquet')
        result['verdict'] = {}
        result['diagnostics'] = {}
        for a in arms:
            basic = rule.decision(phase,a,result)
            extra = c.incremental(phase,result,a,self.against)
            no_deeper = all(min(v['week_saved_pp'],v['day_saved_pp'])>=-1.e-10 for v in extra['gaps'].values())
            result['verdict'][a] = dict(**basic,over=extra,increment=extra['passed'] and no_deeper)
            if self.diagnose is not None:
                result['diagnostics'][a] = self.diagnose(a,data,ledger)
        save(OUT/f'{phase}.json',result)
        if phase=='validation':
            files = ['validation_lock.json','validation.json','validation_weekly.parquet',*self.proof]
            selected = [a for a in arms if result['verdict'][a][self.admit]]
            save(OUT/'choice.json',dict(selected=selected,files={k:sha(OUT/k) for k in files}))
            print('approved validation arms',self.chosen(),flush=True)

    def execute(self,name):
        dict(plan=lambda:self.plan('validation'),validation=lambda:self.settle('validation'),
             conditional=lambda:self.plan('test'),history=lambda:self.settle('test'))[name]()

    def collect(self):
        selected = self.chosen()
        if not selected:
            assert read(OUT/'test.json')['skipped']
            assert not any((OUT/f'test_{k}.parquet').exists() for k in ('allocation','intents','weekly'))
        phases = fixed.PHASES if selected else ('validation',)
        data = fixed.gather(phases)
        data['selected'] = selected
        for p in phases:
            for k in ('verdict','diagnostics'):
                data[p+'_'+k] = read(OUT/f'{p}.json')[k]
        for k in ('compatible','improved','increment'):
            data[k] = [a for a in selected if all(data[p+'_verdict'][a][k] for p in phases)]
        return data

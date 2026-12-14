"""Shared validation gate and dual-fee replay for direction studies with fixed SPLIT legs."""
from pathlib import Path

import pandas as pd

import run_path_average as control
from hybrid_persistent import OUT, read, save, sha

audit, book, fixed = control.audit, control.book, control.fixed
c, avg, REFS = control.c, control.avg, control.REFS
GATES = (*control.GATES, 'increment')


def stages():
    return dict(plan_validation=['validation_lock.json','validation_scenarios.parquet',
                                  'validation_intents.parquet','validation_allocation.parquet'],
           settle_validation=['validation.json','choice.json','validation_weekly.parquet',
                              'validation_intervals.parquet','validation_years.parquet'],
           plan_test=['test_lock.json'],settle_test=['test.json'],report=['summary.json'])


def deps():
    return fixed.deps()+[Path(__file__)]+[Path(m.__file__) for m in
                             (audit,c,c.slim,avg,control,control.trainer)]


def assemble(phase,panel,roster,plans,frames):
    a = c.assemble(phase,panel,roster,plans,frames)
    for k in ('allocation','intents'):
        flat = pd.read_parquet(control.PATHS/f'{phase}_{k}.parquet',filters=[('arm','=','FLAT')])
        a[k] = pd.concat([a[k],flat],ignore_index=True)
    return a


def judge(phase,res,k,w,parent):
    idx = {(row['arm'],row['fee'],row['period']):dict(row) for row in res['metrics']}
    for row in res['paths']:
        if not row['stress']:
            idx[row['arm'],row['fee'],row['period']]['mark'] = row['dd']
    checks = {}
    for period in (('all','early') if phase=='test' else ('all',)):
        for f,_ in book.COSTS:
            def take(arm):
                return idx[arm,f,period]
            segments = [idx[k,f,p]['bp']-idx['BASE',f,p]['bp'] for p in ('early','2020')] if phase=='validation' else []
            v = avg.judge(take(k),take('BASE'),take('MATCH_'+k) if period=='all' else None,segments)
            d = avg.difference(take(k),take(parent))
            v['delta'] = d
            v['increment'] = (min(d['annual_pp'],d['bp'])>1.e-10 and d['sharpe']>=-1.e-10
                     and min(d['week_saved_pp'],d['mark_saved_pp'])>=-1.-1.e-10)
            checks[f'{period}_{f}'] = v
    changes = {a:c.effects(w,k,a) for a in ('FLAT','SPLIT')}
    return dict(gates={g:all(d[g] for d in checks.values()) for g in GATES},
                details=checks,parent=parent,effects=changes)


class Trial:
    def __init__(self,parents,design,lock=()):
        self.parents = parents
        self.design = design
        self.lock = list(lock)

    def choose(self,q):
        return [k for k in self.parents if any(q[k]['gates'][g] for g in control.GATES)]

    def chosen(self):
        q = read(OUT/'choice.json')
        assert all(sha(OUT/k)==v for k,v in q['files'].items())
        assert q['selected']==self.choose(read(OUT/'validation.json')['verdict'])
        return q['selected']

    def arms(self,phase):
        assert phase in fixed.PHASES
        return list(self.parents) if phase=='validation' else self.chosen()

    def plan(self,phase):
        arms = self.arms(phase)
        if arms:
            fixed.seal(phase,arms,self.design(phase,arms))
        else:
            save(OUT/'test_lock.json',dict(arms=[],skipped=True))

    def settle(self,phase):
        allowed = self.arms(phase)
        if not allowed:
            assert phase=='test' and read(OUT/'test_lock.json')['skipped']
            save(OUT/'test.json',dict(skipped=True))
            return
        assert read(OUT/f'{phase}_lock.json')['arms']==allowed
        arms,data = fixed.check_lock(phase,self.design)
        pairs = [(k,r) for k in arms for r in (*REFS,'MATCH_'+k)]
        res = fixed.replay(phase,data,REFS,pairs)
        w = pd.read_parquet(OUT/f'{phase}_weekly.parquet')
        res['verdict'] = {k:judge(phase,res,k,w,self.parents[k]) for k in arms}
        save(OUT/f'{phase}.json',res)
        if phase=='validation':
            files = ['ready.json','validation.json','validation_lock.json','validation_scenarios.parquet',
                     'validation_allocation.parquet','validation_intents.parquet','validation_weekly.parquet',*self.lock]
            save(OUT/'choice.json',dict(selected=self.choose(res['verdict']),files={n:sha(OUT/n) for n in files}))
            print('allowed',self.chosen(),flush=True)

    def summary(self):
        selected = self.chosen()
        phases = fixed.PHASES if selected else ('validation',)
        q = fixed.gather(phases)
        q['selected'] = selected
        for p in phases:
            q[p+'_verdict'] = read(OUT/f'{p}.json')['verdict']
            assert list(q[p+'_verdict'])==self.arms(p)
        for g in GATES:
            q[g] = [k for k in selected if all(q[p+'_verdict'][k]['gates'][g] for p in phases)]
        return q

    def run(self,cmd,extra=None):
        if cmd.startswith('plan_'):
            self.plan(cmd[5:])
        elif cmd.startswith('settle_'):
            self.settle(cmd[7:])
        else:
            assert cmd=='report'
            q = self.summary()
            if extra:
                extra(q)
            save(OUT/'summary.json',q)
            print('final',{k:q[k] for k in GATES},flush=True)

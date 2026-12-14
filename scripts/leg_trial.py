"""Reprice both legs' protection after a change to individual stock targets."""
from pathlib import Path

import numpy as np
import pandas as pd

import direction_trial as trial
from hybrid_persistent import O, OUT, read, save, sha

audit, book, fixed, c, avg = trial.audit, trial.book, trial.fixed, trial.c, trial.avg
DAY = O/'day_root_v1/a001'


def sources():
    src = c.inputs()+fixed.inputs()+book.sources('validation')+book.sources('test')
    src += audit.signed('day_root',['sessions.json'])
    dates = read(DAY/'sessions.json')
    assert len(dates)==455
    for day,expected in dates.items():
        p = DAY/'sessions'/(day+'.npz')
        assert sha(p)==expected
        src.append(p)
    return src


def price_moves(day):
    with np.load(DAY/'sessions'/f'{day:%Y-%m-%d}.npz',allow_pickle=False) as src:
        panel = pd.DataFrame(src['close'],index=src['sessions'],columns=src['columns'])
    assert panel.shape==(282,580) and panel.columns.is_unique and panel.index.is_unique
    assert panel.index.is_monotonic_increasing and panel.index[-1]<=day
    x = panel.ffill(limit=5).to_numpy(float)
    assert (np.isnan(x)|(np.isfinite(x)&(x>0.))).all()
    ret = x[10:]/x[9:-1]-1.
    assert np.isfinite(ret).sum(1).min()>=100
    r = np.where(np.isfinite(ret),ret,np.nanmedian(ret,axis=1,keepdims=True))
    return panel.columns,r,panel.index[-1]


def losses(rows,names,moves,side):
    basket = rows[rows.side==side]
    ids = names.get_indexer(basket.symbol)
    w = basket.unit.to_numpy()
    assert len(ids)>0 and ids.min()>=0 and basket.symbol.is_unique
    assert np.isfinite(w).all() and (w>0.).all() and abs(w.sum()-1.)<1.e-12
    return (-side*moves[:,ids])@w


def hedge(up,trend,l_loss,s_loss):
    args = (l_loss,s_loss,trend) if up else (s_loss,l_loss,-trend)
    h = c.slim.guards(*args)['protect']['SPLIT']
    assert 0.<=h<=.25
    return float(h)


def add_orders(arm,panel,roster,signals,alloc,orders):
    assert signals.index.equals(panel.index[panel.active])
    target = signals.long_target.reindex(panel.index,fill_value=0.)
    level = target[panel.active].mean()
    assert np.array_equal(signals.main_long,signals.long_target.gt(.5))
    actual = book.decision(arm,panel.active,target,'tail')
    match = book.decision('MATCH_'+arm,panel.active,float(level),'tail')
    assert abs(actual.long_target.sum()-match.long_target.sum())<1.e-12
    for part in (actual,match):
        alloc.append(part)
        orders.append(c.orders(roster,part))


def effects(w,arm,parent):
    changes = {}
    for fee,_ in book.COSTS:
        rows = w[w.fee==fee]
        a,b = [rows[rows.arm==k].set_index('date',verify_integrity=True) for k in (arm,parent)]
        assert a.index.equals(b.index)
        components = pd.DataFrame(dict(gross=a.gross_ret-b.gross_ret,trade=b.trading_cost-a.trading_cost,
                                       borrow=b.borrow_cost-a.borrow_cost,net=a.net-b.net))*1.e4
        np.testing.assert_allclose(components.iloc[:,:3].sum(axis=1),components.net,atol=1.e-9,rtol=0.)
        changes[str(fee)] = dict(**components.mean().to_dict(),turnover=float((a.turnover-b.turnover).mean()),
                                share_changed=int(((a.long_target-b.long_target).abs()>1.e-12).sum()))
    return changes


def verdict(phase,res,k,w,parent):
    idx = {(row['arm'],row['fee'],row['period']):dict(row) for row in res['metrics']}
    for row in res['paths']:
        if not row['stress']:
            idx[row['arm'],row['fee'],row['period']]['mark'] = row['dd']
    checks = {}
    for period in (('all','early') if phase=='test' else ('all',)):
        for f,_ in book.COSTS:
            def take(arm):
                return idx[arm,f,period]
            pieces = ('early','2020') if phase=='validation' else ()
            segments = [idx[k,f,p]['bp']-idx['BASE',f,p]['bp'] for p in pieces]
            v = avg.judge(take(k),take('BASE'),take('MATCH_'+k) if period=='all' else None,segments)
            d = avg.difference(take(k),take(parent))
            v['delta'] = d
            v['increment'] = (min(d['annual_pp'],d['bp'])>1.e-10 and d['sharpe']>=-1.e-10
                     and min(d['week_saved_pp'],d['mark_saved_pp'])>=-1.-1.e-10)
            v['simpler'] = v['full'] and avg.inside(d)
            checks[f'{period}_{f}'] = v
    return dict(gates={g:all(d[g] for d in checks.values()) for g in (*trial.GATES,'simpler')},
                details=checks,parent=parent,effects={parent:effects(w,k,parent)})


class LegTrial(trial.Trial):
    def __init__(self,parents,design,refs=None,lock=()):
        super().__init__(parents,design,lock)
        self.refs = c.REFS if refs is None else refs

    def settle(self,phase):
        allowed = self.arms(phase)
        if not allowed:
            assert phase=='test' and read(OUT/'test_lock.json')['skipped']
            save(OUT/'test.json',dict(skipped=True))
            return
        assert read(OUT/f'{phase}_lock.json')['arms']==allowed
        arms,data = fixed.check_lock(phase,self.design)
        pairs = [(k,r) for k in arms for r in (*self.refs,'MATCH_'+k)]
        res = fixed.replay(phase,data,self.refs,pairs)
        w = pd.read_parquet(OUT/f'{phase}_weekly.parquet')
        res['verdict'] = {k:verdict(phase,res,k,w,self.parents[k]) for k in arms}
        save(OUT/f'{phase}.json',res)
        if phase=='validation':
            files = ['ready.json','validation.json','validation_lock.json','validation_scenarios.parquet',
                     'validation_allocation.parquet','validation_intents.parquet','validation_weekly.parquet',*self.lock]
            save(OUT/'choice.json',dict(selected=self.choose(res['verdict']),files={n:sha(OUT/n) for n in files}))
            print('allowed',self.chosen(),flush=True)

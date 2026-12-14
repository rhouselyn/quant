"""Pair the same signed weekly directions with equal, budgeted and protected sleeves."""
import numpy as np
import pandas as pd

import paired_head_audit as audit
import root_choices as c
from hybrid_persistent import O,read,sha

book,marks = c.book,audit.marks
SOURCE = O/'root_pairs_v1/a001'
IDS = list(range(1,40))
SLOTS = ('selected','last')
ARMS = ('MEAN100','MEANSEL','FINAL3')
VALUE = ['bp','cagr','sharpe','dd','mark']
DIFF = ['bp','annual_pp','sharpe','week_saved_pp','mark_saved_pp']
TESTS = dict(mean=['bp'],risk=DIFF[2:],full=DIFF)


def scores(phase,slot,dates):
    assert slot in SLOTS
    key = read(SOURCE/'frozen.json')[phase]
    path = SOURCE/f'{phase}_scores.parquet'
    assert sha(path)==key['sha'] and dates.strftime('%Y-%m-%d').tolist()==key['dates']
    g = pd.read_parquet(path,filters=[('family','=','fresh'),('slot','=',slot)]).sort_values('init')
    if g.init.tolist()!=IDS:
        raise ValueError('need every original restart once')
    values = np.stack([np.fromstring(row,sep=',') for row in g.signals])
    assert values.shape==(39,len(dates)) and np.isfinite(values).all()
    np.testing.assert_array_equal(np.sum(values<=0.,axis=1),g.short)
    return values


def targets(panel,roster,tape,phase):
    matched,active = book.roster(phase)
    assert active.equals(panel.active)
    tables = {}
    for up in (False,True):
        bit = float(up)
        d = book.decision('U',active,bit)
        tables['U',up] = tape.dense(book.orders(matched,d))
        d = book.decision('B',active,bit,'tail')
        tables['B',up] = tape.dense(c.orders(roster,d))
        d = book.decision('S',active,panel['up' if up else 'down'],'tail')
        tables['S',up] = tape.dense(c.orders(roster,d))
    return tables


def diagnose(phase,slot):
    panel,roster,_ = c.decode(phase)
    dates = panel.index
    active = panel.active
    decisions = scores(phase,slot,dates[active])
    tape = book.Tape(pd.read_parquet(book.frame_path(phase)),dates)
    tables = targets(panel,roster,tape,phase)
    previous,_ = c.identity(phase,tape,panel,roster)
    known = previous.main_long.reindex(dates,fill_value=False).to_numpy()
    old = c.reference(phase,'intents')
    for key,arm in zip(('U','B','S'),('ROOT','XBUDGET','SPLIT'),strict=True):
        expect = tape.dense(old.loc[old.arm.eq(arm)])
        actual = np.where(known[:,None,None],tables[key,True],tables[key,False])
        np.testing.assert_allclose(actual,expect,atol=1.e-12,rtol=0.)
    market = marks.market(tape)
    tracks = {k:marks.paths(tape,market,v*tape.fill) for k,v in tables.items()}
    ref = pd.read_parquet(SOURCE/'comparisons.parquet',filters=[('slot','=',slot)]).set_index(
        ['init','fee','weeks'],verify_integrity=True)
    results = []
    memo = {}
    signs = np.zeros(len(active),bool)
    for i,z in zip(IDS,decisions,strict=True):
        signs[active.to_numpy()] = z>0.
        sig = signs.tobytes()
        if sig not in memo:
            memo[sig] = {}
            for arm in ('U','B','S'):
                target = np.where(signs[:,None,None],tables[arm,True],tables[arm,False])
                trail = [tracks[arm,bool(up)][j] for j,up in enumerate(signs)]
                for fee,rate in book.COSTS:
                    w = tape.replay(target,fee,rate)
                    path = marks.account(tape,trail,w)
                    for n in ([153] if phase=='validation' else [295,255]):
                        stats = audit.measure(tape,path,w,w.net.to_numpy(),n)
                        g = w.iloc[:n]
                        memo[sig][arm,fee,n] = dict(**stats,turn=float(g.turnover.mean()),
                            gross=float(g.gross_ret.mean()*1.e4),trade=float(g.trading_cost.mean()*1.e4),
                            borrow=float(g.borrow_cost.mean()*1.e4))
        for (arm,fee,n),values in memo[sig].items():
            if arm=='U':
                row = ref.loc[i,fee,n]
                for k in VALUE:
                    np.testing.assert_allclose(values[k],row['new_'+k],atol=1.e-10,rtol=0.)
            results.append(dict(slot=slot,init=i,arm=arm,fee=fee,weeks=n,
                                pattern=np.packbits(signs[:n]).tobytes().hex(),**values))
        if i%10==0 or i==39:
            print(phase,slot,'matched',i,'of 39',flush=True)
    return pd.DataFrame(results)


def criteria(g,columns):
    if g.duplicated(['init','fee']).any() or sorted(g.fee.unique())!=[10,30] or any(
            sorted(q.init.tolist())!=IDS for _,q in g.groupby('fee')):
        raise ValueError('not 39 matched pairs at both fees')
    eps = 1.e-10
    wins = (g[columns]>eps).all(axis=1).groupby(g.init).all()
    assert len(wins)==39
    ok = bool((g.groupby('fee')[columns].median()>eps).all().all())
    return dict(ids=[int(k) for k in wins.index[wins]],passed=bool(wins.sum()>=26 and ok),medians=ok)


def summary(table):
    result,rows = {},[]
    assert set(table.slot)==set(SLOTS) and set(table.arm)=={'B','S','U'} and len(table)==39*2*3*3*2
    for slot,g in table.groupby('slot'):
        result[slot] = {}
        for a,b in [('B','U'),('S','B'),('S','U')]:
            key = a+'-'+b
            x,y = [g[g.arm==name].set_index(['fee','weeks','init'],verify_integrity=True).sort_index()
                   for name in (a,b)]
            assert x.index.equals(y.index) and x.pattern.equals(y.pattern)
            diff = (x[VALUE]-y[VALUE])*np.array([1.,100.,1.,-100.,-100.])
            diff.columns = DIFF
            d = diff.reset_index().assign(slot=slot,pair=key)
            rows.append(d)
            passes = {}
            for kind,columns in TESTS.items():
                windows = {str(n):criteria(group,columns) for n,group in d.groupby('weeks')}
                assert set(windows)=={'153','295','255'}
                common = set.intersection(*(set(v['ids']) for v in windows.values()))
                passes[kind] = dict(windows=windows,common=sorted(common),
                                     passed=all(v['passed'] for v in windows.values()))
            result[slot][key] = passes
    combined = {k:{test:all(result[slot][k][test]['passed'] for slot in SLOTS) for test in TESTS}
                for k in result['last']}
    return dict(by_slot=result,both=combined),pd.concat(rows,ignore_index=True)

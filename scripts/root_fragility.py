"""Attribution of the pre-identified single-name sensitive ROOT decisions."""
from pathlib import Path
import json

import numpy as np
import pandas as pd

import root_choices as c
from hybrid_persistent import OUT,O,read,save

book,fixed = c.book,c.fixed
KIT = O/'plain_kit_v1/a001'
STATES = ('fragile','stable','cash')


def flags(phase,panel):
    raw = pd.read_parquet(KIT/f'{phase}_panel.parquet')
    raw['date'] = pd.to_datetime(raw.date)
    raw = raw.set_index('date')
    assert raw.index.equals(panel.index) and raw.active.equals(panel.active)
    f = raw[raw.active].copy()
    ref = c.reference(phase,'scenarios').set_index('date')
    assert f.index.equals(ref.index)
    np.testing.assert_allclose(f.score,ref.score,atol=1.e-10,rtol=0.)
    f = f[['score','main_long','flips','risk']].copy()
    f['main_long'] = f.main_long.astype(bool)
    f['flips'] = f.flips.astype(int)
    np.testing.assert_array_equal(ref.main_long,f.main_long)
    assert int(f.flips.gt(0).sum())==(8 if phase=='validation' else 41)
    facts = f.pop('risk').map(json.loads)
    f['opposed'] = facts.map(lambda x:x['opposed'])
    f['split'] = facts.map(lambda x:x['protect']['SPLIT'])
    np.testing.assert_allclose(f.split,ref.hedge,atol=1.e-12,rtol=0.)
    np.testing.assert_array_equal(panel.trend.loc[f.index]*np.where(f.main_long,1.,-1.)<0,f.opposed)
    f['fragile'] = f.flips.gt(0)
    return f


def protection(f):
    base = f.split.to_numpy()
    raw = np.minimum(.25,f.flips.to_numpy()/50.)
    h = np.where(f.opposed,np.maximum(raw,base),base)
    assert (h<=.25).all() and (h>=base).all()
    return h


def design(phase,arms):
    assert arms==['JACK']
    panel,roster,_ = c.decode(phase)
    f = flags(phase,panel)
    f['hedge'] = protection(f)
    f['arm'] = 'JACK'
    f['long_target'] = np.where(f.main_long,1.-f.hedge,f.hedge)
    a = book.decision('JACK',panel.active,f.long_target.reindex(panel.index,fill_value=0.),'tail')
    data = c.assemble(phase,panel,roster,[a],[f.rename_axis('date').reset_index()])
    return data


def decline(path,groups,expected):
    """Assign each log increment to its ending mark's weekly holding date."""
    q = path.reset_index(drop=True)
    assert q.node.iloc[0]=='start' and q.time.is_monotonic_increasing and q.time.is_unique
    v = np.log(q.nav.to_numpy())
    ii = int(np.argmax(np.maximum.accumulate(v)-v))
    i = int(np.argmax(v[:ii+1]))
    np.testing.assert_allclose(-np.expm1(v[ii]-v[i]),expected,atol=1.e-12,rtol=0.)
    changes = -100.*np.diff(v[i:ii+1])
    tags = groups.loc[q.date.iloc[i+1:ii+1]].to_numpy()
    value = {s:float(changes[tags==s].sum()) for s in STATES}
    assert abs(sum(value.values())-100.*(v[i]-v[ii]))<1.e-10
    return dict(dd=expected,peak=q.time.iloc[i].isoformat(),trough=q.time.iloc[ii].isoformat(),**value)


def group_returns(g,base,by):
    assert g.index.equals(base.index) and g.index.equals(by.index)
    rows = []
    for key in STATES:
        mask = by.eq(key)
        q = g[mask]
        if q.empty:
            continue
        rows.append(dict(bucket=key,n=len(q),wins=int(q.net.gt(0).sum()),mean_bp=float(q.net.mean()*1.e4),
                         turn=float(q.turnover.mean()),gross=float(q.gross_ret.mean()*1.e4),
                         trading=float(q.trading_cost.mean()*1.e4),borrow=float(q.borrow_cost.mean()*1.e4),
                         pnl=float(np.log1p(q.net).sum()*100.),contribution=float(q.net.sum()*1.e4/len(g)),
                         vs_base=float((q.net-base.net[mask]).sum()*1.e4/len(g))))
    assert abs(sum(a['pnl'] for a in rows)-100.*np.log1p(g.net).sum())<1.e-10
    assert abs(sum(a['vs_base'] for a in rows)-1.e4*(g.net-base.net).mean())<1.e-10
    return rows


def reverse(phase,panel,roster,flags,ledger):
    """Change exactly ONE date, each time restarting from the same original path."""
    t = book.Tape(pd.read_parquet(book.frame_path(phase)),panel.index)
    prior,errors = c.identity(phase,t,panel,roster)
    a = c.choice(panel,'SPLIT',prior.main_long)
    old = t.dense(c.orders(roster,a))
    opposite = t.dense(c.orders(roster,c.choice(panel,'OTHER',~prior.main_long)))
    events = []
    for day,r in flags[flags.fragile].iterrows():
        i = panel.index.get_loc(day)
        target = old.copy()
        target[i] = opposite[i]
        for fee,rate in book.COSTS:
            b = ledger[ledger.arm.eq('SPLIT')&ledger.fee.eq(fee)].reset_index(drop=True)
            alt = t.replay(target,fee,rate)
            assert b.date.iloc[i]==day and len(alt)==len(b)
            np.testing.assert_allclose(b.net.iloc[:i],alt.net.iloc[:i],atol=1.e-12,rtol=0.)
            delta = (b.net-alt.net)*10000.
            follow = (alt.trading_cost.iloc[i+1:]-b.trading_cost.iloc[i+1:])*10000.
            np.testing.assert_allclose(delta.iloc[i+1:],follow,atol=1.e-8,rtol=0.)
            step = np.log1p(b.net)-np.log1p(alt.net)
            events.append(dict(phase=phase,date=day,fee=fee,main_long=r.main_long,k=r.flips,opposed=r.opposed,
                            split=r.split,score=r.score,changed=float(np.minimum(*target[i].sum(1))),
                            original=b.net.iloc[i]*10000.,opposite=alt.net.iloc[i]*10000.,
                            now_bp=delta.iloc[i],next_bp=delta.iloc[i+1:i+2].sum(),later_bp=delta.iloc[i+2:].sum(),
                            after_fee_bp=follow.sum(),log_bp=step.sum()*10000.))
    return events,errors


def attribution(phase):
    paths = read(c.PLAIN/'summary.json')['paths']
    panel,roster,_ = c.decode(phase)
    f = flags(phase,panel)
    groups = pd.Series('cash',index=panel.index)
    groups.loc[f.index] = np.where(f.fragile,'fragile','stable')
    ledger = c.reference(phase,'weekly')
    breakdown,draw = [],[]
    for fee,_ in book.COSTS:
        rows = ledger[ledger.fee.eq(fee)]
        base = rows[rows.arm.eq('BASE')].set_index('date')
        for name in c.REFS:
            w = rows[rows.arm.eq(name)].set_index('date')
            breakdown += [dict(phase=phase,arm=name,fee=fee,**r) for r in group_returns(w,base,groups)]
            d = pd.read_parquet(c.PLAIN/f'{phase}_{name}_{fee}.parquet')
            assert w.index.equals(pd.DatetimeIndex(d[d.node.eq('week')].date))
            close = d[d.node.eq('close')]
            assert (close.time>close.date.map(w.entry_at)).all() and (close.time<close.date.map(w.exit_at)).all()
            np.testing.assert_array_equal(d[d.node.eq('week')].time.to_numpy(),w.exit_at.to_numpy())
            np.testing.assert_allclose(d[d.node.eq('week')].nav,(1.+w.net).cumprod(),atol=1.e-10,rtol=0.)
            prior, = [r for r in paths if r['phase']==phase and r['fee']==fee and r['arm']==name
                       and r['period']=='all' and not r['stress']]
            for label,path in [('week_dd',d[~d.node.eq('close')]),('dd',d)]:
                dec = decline(path,groups,prior[label])
                if label=='dd':
                    assert all(dec[k]==prior[k] for k in ('peak','trough'))
                draw.append(dict(phase=phase,arm=name,fee=fee,measure=label,**dec))
    events,identity = reverse(phase,panel,roster,f,ledger)
    for label,records in [('groups',breakdown),('loss',draw),('flips',events)]:
        save(OUT/f'{phase}_{label}.parquet',pd.DataFrame(records))
    save(OUT/f'{phase}_audit.json',dict(identity=identity,n=int(f.fragile.sum()),flips=int(f.flips.sum()),
        against=int((f.fragile&f.opposed).sum()),protected=int((f.fragile&f.split.gt(0.)).sum())))
    print('flagged active dates',phase,int(f.fragile.sum()),flush=True)

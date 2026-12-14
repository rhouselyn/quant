"""Both independent basket choices for the stateless ROOT protection account."""
import json

import numpy as np
import pandas as pd

import continuation_account as audit
import root_slim as slim
from hybrid_persistent import O,read,sha

book,fixed = audit.book,audit.fixed
KIT = O/'root_kit_v1/a001'
PLAIN = O/'plain_guard_v1/a001'
REFS = {a:PLAIN for a in ('BASE','TAIL','ROOT','XBUDGET','SPLIT')}


def inputs():
    p = audit.signed('root_kit',[f'{k}.npz' for k in fixed.PHASES])
    p += audit.signed('plain_guard',[f'{k}_{f}.parquet' for k in fixed.PHASES
                              for f in ('weekly','intents','allocation','scenarios')])
    for k in fixed.PHASES:
        p += book.locked(book.BENCH/'manifest.json',book.frame_path(k))
    return p


def decode(phase):
    path = KIT/f'{phase}.npz'
    assert sha(path)==read(KIT/'summary.json')['files'][path.name]
    with np.load(path,allow_pickle=False) as blob:
        data = json.loads(blob['observations'].tobytes())
        features = {s:blob[f'x{s}'] for s in slim.SEEDS}
    raw,legs = [],[]
    for row in data:
        market = row['market']
        day = pd.Timestamp(market['date'])
        assert day<=pd.Timestamp('2026-10-09')
        rec = dict(date=day,active=market['active'],up=0.,down=0.)
        if rec['active']:
            long,short,_,_ = slim.baskets(market)
            for side,basket in ((1,long),(-1,short)):
                for symbol,w in sorted(basket.items()):
                    legs.append(dict(date=day,symbol=symbol,side=side,unit=w))
            shock = row['shock']
            trend = market['trend']+.12*7/365.
            rec.update(through=shock['through'],trend=trend)
            assert pd.Timestamp(shock['through'])<=day
            for up,key in ((True,'up'),(False,'down')):
                main,other = ('long','short') if up else ('short','long')
                f = slim.guards(shock[main],shock[other],trend if up else -trend)
                h = f['protect']['SPLIT']
                assert 0<=h<=.25
                rec[key] = 1.-h if up else h
        raw.append(rec)
    panel = pd.DataFrame(raw).set_index('date')
    roster = pd.DataFrame(legs)
    assert panel.active.equals(book.roster(phase)[1].astype(bool))
    assert all(len(v)==panel.active.sum() for v in features.values())
    np.testing.assert_allclose(roster.groupby(['date','side']).unit.sum(),1.,rtol=0,atol=1.e-12)
    assert not roster.duplicated(['date','symbol','side']).any()
    return panel,roster,features


def choice(panel,name,up):
    assert up.index.equals(panel.index[panel.active])
    direction = up.reindex(panel.index,fill_value=False)
    return book.decision(name,panel.active,np.where(direction,panel.up,panel.down),'tail')


def orders(roster,allocation):
    rows = roster.merge(allocation,on='date',how='left',validate='many_to_one',sort=False)
    rows['target'] = rows.unit*np.where(rows.side==1,rows.long_target,rows.short_target)
    assert rows.target.notna().all() and rows.target.ge(0.).all()
    return rows[['date','symbol','side','target','arm']]


def reference(phase,key):
    return pd.read_parquet(PLAIN/f'{phase}_{key}.parquet',filters=[('arm','in',list(REFS))])


def identity(phase,tape,panel,roster):
    source = reference(phase,'scenarios').set_index('date')
    assert set(source.arm)=={'SPLIT'} and source.index.equals(panel.index[panel.active])
    alloc = choice(panel,'SPLIT',source.main_long)
    target = tape.dense(orders(roster,alloc))
    prior = reference(phase,'intents')
    expected = tape.dense(prior.loc[prior.arm=='SPLIT'])
    np.testing.assert_allclose(target,expected,rtol=0,atol=1.e-12)
    old = reference(phase,'weekly')
    errors = [book.assert_same(tape.replay(target,fee,rate),old.loc[(old.arm=='SPLIT')&(old.fee==fee)])
              for fee,rate in book.COSTS]
    return source,dict(weights=float(np.max(np.abs(target-expected))),weekly=errors)


def assemble(phase,panel,roster,plans,scenarios):
    alloc = [reference(phase,'allocation')]
    intents = [reference(phase,'intents')]
    assert all(set(m.arm)==set(REFS) for m in (*alloc,*intents))
    for actual in plans:
        level = actual.long_target[panel.active.to_numpy()].mean()
        other = book.decision('MATCH_'+actual.arm.iloc[0],panel.active,float(level),'tail')
        assert abs(actual.long_target.sum()-other.long_target.sum())<1.e-12
        for part in (actual,other):
            alloc.append(part)
            intents.append(orders(roster,part))
    return dict(allocation=pd.concat(alloc,ignore_index=True),intents=pd.concat(intents,ignore_index=True),
                scenarios=pd.concat(scenarios,ignore_index=True))


def incremental(phase,res,arm,other):
    scores = {(r['arm'],r['fee']):r for r in res['metrics'] if r['period']=='all'}
    daily = {(r['arm'],r['fee']):r['dd'] for r in res['paths'] if not r['stress'] and r['period']=='all'}
    gap = {}
    for fee,_ in book.COSTS:
        a,b = scores[arm,fee],scores[other,fee]
        gap[str(fee)] = dict(bp=a['bp']-b['bp'],annual_pp=100.*(a['cagr']-b['cagr']),sharpe=a['sharpe']-b['sharpe'],
            week_saved_pp=100.*(b['dd']-a['dd']),day_saved_pp=100.*(daily[other,fee]-daily[arm,fee]))
    eps = 1.e-10
    return dict(phase=phase,passed=all(v['bp']>eps and v['annual_pp']>eps and v['sharpe']>=-eps and
                   min(v['week_saved_pp'],v['day_saved_pp'])>=-1.-eps for v in gap.values()),gaps=gap)


def effects(ledger,arm,other):
    """A first-week direction difference and a separate next-week turnover effect."""
    out = {}
    for fee,_ in book.COSTS:
        f = ledger[ledger.fee.eq(fee)]
        a = f[f.arm.eq(arm)].set_index('date')
        b = f[f.arm.eq(other)].set_index('date')
        assert a.index.equals(b.index)
        change = (a.long_target-b.long_target).abs()>1.e-12
        follow = change.shift(1,fill_value=False)&~change
        delta = (a.net-b.net)*10000.
        rest = ~change&~follow
        # A different transaction charge changes the next NAV denominator. Even when both
        # targets subsequently agree, tiny cost differences can persist beyond one week.
        for field in ("gross_ret","borrow_cost"):
            np.testing.assert_allclose(a.loc[~change,field],b.loc[~change,field],rtol=0,atol=1.e-12)
        np.testing.assert_allclose(delta.loc[rest],((b.trading_cost-a.trading_cost)*10000.).loc[rest],
                                   rtol=0,atol=1.e-8)
        out[str(fee)] = dict(changed=int(change.sum()),follow=int(follow.sum()),
            same=float(delta[change].sum()/len(delta)),next=float(delta[follow].sum()/len(delta)),
            carry=float(delta.loc[rest].sum()/len(delta)),
            wins=int((delta[change]>1.e-10).sum()),mean=float(delta.mean()))
    return out

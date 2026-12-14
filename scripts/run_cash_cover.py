"""Does the extra long/short pair add value to pre-committed net exposure?"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

import root_choices as c
import root_cash as policy
import run_plain_kit as validated
import hybrid_guard_trial as trial
from hybrid_persistent import ROOT,OUT,sha,save

book = c.book
PROTOCOL = ROOT/'docs/research_20261214_cash_cover_protocol.md'
NEEDS = ['root_kit_a001_report','plain_guard_a001_report','plain_kit_a001_report','plain_supply_a001_report']
DEPS = [Path(mod.__file__) for mod in (c,c.audit,c.slim,policy,validated)]
ARMS = policy.RULES
PAIRS = [('PAIRSAFE','SINGLE')]
REFS = c.REFS


def inputs():
    files = c.inputs()+c.audit.signed('plain_kit',['test_panel.parquet','validation_panel.parquet'])
    files += c.audit.signed('plain_supply',['cases.parquet'])
    for m in (c.slim,validated):
        src = c.audit.run('plain_kit')/'source'/Path(m.__file__).name
        assert sha(Path(m.__file__))==sha(src)
        files.append(src)
    for s,digest in c.slim.WEIGHTS.items():
        p = c.KIT/'weights'/f's{s}.json'
        assert sha(p)==digest
        files.append(p)
    return files+[ROOT/f'docs/research_20261214_{tag}_results.md' for tag in ('plain_kit','plain_guard','plain_supply')]


def preflight():
    paths = inputs()
    x = np.full(20,.02)
    assert policy.guard(x,-2.*x,.2)['keep']
    assert not policy.guard(x,-x,.2)['keep']
    assert not policy.guard(x,2.*x,.2)['keep']
    panel,legs,_ = c.decode('validation')
    t = book.Tape(pd.read_parquet(book.frame_path('validation')),panel.index)
    _,identity = c.identity('validation',t,panel,legs)
    models = c.slim.weights(c.KIT/'weights')
    selected = [r for r in validated.items('validation') if r['market']['active']][:20]
    full = [policy.step(q,models) for q in selected]
    assert all(q['shock']['through']<=q['market']['date'] for q in selected)
    assert [policy.step(q,models) for q in selected[:11]]==full[:11]
    save(OUT/'ready.json',dict(inputs=len(paths),identity=identity,prefix=11))


def design(phase,arms):
    models = c.slim.weights(c.KIT/'weights')
    panel,legs,_ = c.decode(phase)
    observations = [policy.step(q,models) for q in validated.items(phase)]
    assert [r['date'] for r in observations]==panel.index.strftime('%Y-%m-%d').tolist()
    assert [r['active'] for r in observations]==panel.active.tolist()
    split,expected,rows = {},{},[]
    for r in observations:
        if not r['active']:
            continue
        t = pd.Timestamp(r['date'])
        for p in r['split']:
            split[t,p['side'],p['symbol']] = p['weight']
        for arm in arms:
            h,up = r['protect'],r['main_long']
            g = r['guard']
            keep = arm=='PAIRSAFE' and g['keep']
            a,b = policy.exposure(up,h,keep)
            order = r['targets'][arm]
            for p in order:
                expected[arm,t,p['side'],p['symbol']] = p['weight']
            rows.append(dict(date=t,arm=arm,main_long=up,score=r['score'],h=h,keep=keep,paired=h if keep else 0.,
                         buy=a,sell=b,cash=1.-a-b,premium=g['premium'],
                         **{k+str(i):v for k in ('hedge','single') for i,v in enumerate(g[k])}))
    f = pd.DataFrame(rows)
    schedules,weights = [c.reference(phase,'allocation')],[c.reference(phase,'intents')]
    ref = weights[0]
    prior = {(r.date,r.side,r.symbol):r.target for r in ref[ref.arm.eq('SPLIT')&ref.target.gt(0.)].itertuples()}
    assert split.keys()==prior.keys() and max(abs(v-prior[k]) for k,v in split.items())<=1.e-12
    plan = schedules[0][schedules[0].arm.eq('SPLIT')].set_index('date')
    for k in arms:
        d = f[f.arm.eq(k)].set_index('date')
        assert d.index.equals(panel.index[panel.active])
        use = d[['buy','sell']]
        matched = use.groupby(d.main_long).transform('mean')
        np.testing.assert_allclose(use.groupby(d.main_long).sum(),matched.groupby(d.main_long).sum(),atol=1.e-12,rtol=0.)
        for name,shares in [(k,use),('MATCH_'+k,matched)]:
            a = shares.reindex(panel.index,fill_value=0.)
            assert (a.buy+a.sell<=1.+1.e-12).all() and min(a.min())>=0.
            if name==k:
                np.testing.assert_allclose(a.buy-a.sell,plan.long_target-plan.short_target,rtol=0.,atol=1.e-12)
            schedule = pd.DataFrame(dict(arm=name,date=a.index,kind='tail',long_target=a.buy.values,short_target=a.sell.values))
            placed = c.orders(legs,schedule)
            if k==name:
                for r in placed[placed.target.gt(0.)].itertuples():
                    assert abs(expected.pop((name,r.date,r.side,r.symbol))-r.target)<=1.e-12
            schedules.append(schedule)
            weights.append(placed)
    assert not expected
    return dict(allocation=pd.concat(schedules,ignore_index=True),intents=pd.concat(weights,ignore_index=True),scenarios=f)


def diagnose(arms,frames,w):
    details = {}
    for k,g in frames['scenarios'].groupby('arm'):
        z = dict(active=len(g),protected=int(g.h.gt(0.).sum()),paired=int(g.keep.sum()),
                 reserved=int(g.cash.gt(1.e-12).sum()),mean_cash=float(g.cash.mean()),
                 mean_pair=float(g.paired.mean()),max_cash=float(g.cash.max()))
        for f,_ in book.COSTS:
            cols = ['net','gross_ret','trading_cost','borrow_cost','turnover','long_w','short_w']
            out = w[w.fee.eq(f)].groupby('arm')[cols].mean()
            diff = out.loc[k]-out.loc['SPLIT']
            assert abs(diff['net']-diff.gross_ret+diff.trading_cost+diff.borrow_cost)<1.e-12
            z[str(f)] = diff.to_dict()
        details[k] = z
    return details


if __name__=='__main__':
    trial.run(sys.modules[__name__])

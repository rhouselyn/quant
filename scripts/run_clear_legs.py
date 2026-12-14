"""Replace TAIL with the signed REAL coefficients; protection is recomputed after reweighting."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

import clear_weights as linear
import liquid_legs as p6
import leg_trial as legs
from hybrid_persistent import ROOT, OUT, publish, read, save, sha

book,c,audit,fixed = legs.book,legs.c,legs.audit,legs.fixed
PROTOCOL = ROOT/'docs/research_20261214_clear_legs_protocol.md'
FLOW = audit.run('liquid_six')
MARKS = fixed.review.marks
PARENTS = dict(CLEAR='FLOWSP',CLEAR2='SPLIT')
REFS = dict(**c.REFS,FLOWSP=FLOW)
CALENDAR = audit.run('b0_origin')/'calendar.npz'


def inputs():
    files = legs.sources()+audit.signed('b0_origin',['calendar.npz'])
    files += audit.signed('liquid_six',[f'{p}_{k}.parquet' for p in fixed.PHASES
              for k in ('intents','allocation','scenarios','weekly')])
    files += book.locked(fixed.ADD/'summary.json',fixed.ADD/'fit.json')
    for s in c.slim.SEEDS:
        p = c.KIT/'weights'/f's{s}.json'
        assert sha(p)==c.slim.WEIGHTS[s]==read(c.KIT/'summary.json')['files'][str(p.relative_to(c.KIT))]
        files.append(p)
    prior = FLOW/'source'/Path(p6.__file__).name
    assert sha(prior)==sha(Path(p6.__file__))==read(FLOW/'manifest.json')['files'][str(prior)]
    return list(dict.fromkeys([*files,prior,ROOT/'tests/test_clear_legs.py',
         ROOT/'docs/research_20261214_clear_legs_recovery.md',ROOT/'docs/evidence/20261214_clear_legs_recovery/a001.json',
         ROOT/'docs/research_20261213_additive_weights_results.md',ROOT/'docs/research_20261214_b0_origin_results.md',
         ROOT/'docs/research_20261214_liquid_six_results.md']))


def evaluate(series,day,symbols,rule,previous):
    names = pd.Index(series['names'])
    dates = pd.DatetimeIndex(series['dates'])
    n = dates.searchsorted(day,side='right')
    ix = names.get_indexer(symbols)
    assert len(set(ix))==20 and ix.min()>=0 and n>=32 and dates[n-1]<=day
    x = series['x'][n-32:n,ix].transpose(1,0,2)
    detail = linear.step(symbols,x,rule,previous)
    return pd.DataFrame(dict(date=day,through=dates[n-1],**detail))


def rebuild(phase,r,dates):
    with np.load(CALENDAR,allow_pickle=False) as z:
        series = {k:z[k] for k in ('dates','names','x')}
    fit = read(fixed.ADD/'fit.json')
    assert pd.Timestamp(fit['latest'])<pd.Timestamp('2018-01-01',tz='Asia/Shanghai')
    rule = fit['REAL']
    assert rule['days']==406 and rule['samples']==7845
    prev,terms = {},[]
    names = r[r.side==1].groupby('date').symbol.apply(sorted)
    assert names.index.equals(dates)
    for i,(day,ids) in enumerate(names.items()):
        frame = evaluate(series,day,ids,rule,prev)
        if i in (0,13,len(dates)//2,len(dates)-1):
            n = pd.DatetimeIndex(series['dates']).searchsorted(day,side='right')
            cut = dict(names=series['names'],dates=series['dates'][:n],x=series['x'][:n])
            pd.testing.assert_frame_equal(evaluate(cut,day,ids,rule,prev),frame,check_exact=True)
        prev = dict(zip(ids,frame.weight,strict=True))
        terms.append(frame)
    data = pd.concat(terms,ignore_index=True)
    prior = pd.read_parquet(fixed.ADD/f'{phase}_weights.parquet',columns=[*book.KEY,'REAL'])
    x = data.merge(prior,on=book.KEY,validate='one_to_one',how='outer')
    assert len(x)==20*len(dates) and not x.isna().any().any()
    np.testing.assert_allclose(x.weight,x.REAL,rtol=0.,atol=1.e-12)
    np.testing.assert_allclose(x[list(linear.FIELDS)].sum(1),x.score,rtol=0,atol=1.e-12)
    return x


def reference(phase,part):
    return pd.read_parquet(FLOW/f'{phase}_{part}.parquet',filters=[('arm','=','FLOWSP')])


def directions(features,dates):
    models = c.slim.weights(c.KIT/'weights')
    values = []
    for s in c.slim.SEEDS:
        f = features[s].astype(float)
        x = np.stack([f[:,:40].mean(1),f[:,40:].mean(1)],axis=1)
        pred = c.slim.leg_values(x,models[s])
        values.append(pred.sum(1)+models[s]['output.bias'][0])
    return pd.Series(np.mean(values,axis=0),index=dates)


def shorts(r,dates,arm,units):
    if arm=='CLEAR2':
        return units.loc[units.side.eq(-1)].copy()
    cal = pd.DatetimeIndex(pd.read_parquet(MARKS.CAL,columns=['trade_date']).trade_date)
    a,b = cal.searchsorted([dates[0],dates[-1]],side='right')
    grid = cal[a-20:b]
    daily = pd.read_parquet(MARKS.RAW,columns=[*book.KEY,'amount'],
                           filters=[('date','>=',grid[0]),('date','<=',grid[-1])])
    flow = daily.pivot(index='date',columns='symbol',values='amount').reindex(grid)
    out = []
    for day,g in r[r.side.eq(-1)].groupby('date'):
        names = g.sort_values('rank').symbol.tolist()
        part = flow.loc[:day].tail(20)
        w,_ = p6.dollars(part,day,names)
        out.append(pd.DataFrame(dict(date=day,symbol=names,side=-1,unit=[w[k] for k in names])))
    return pd.concat(out,ignore_index=True)


def design(phase,arms):
    panel,units,features = c.decode(phase)
    active = panel.index[panel.active]
    direction = directions(features,active)
    r,ok = book.roster(phase)
    assert panel.active.equals(ok)
    terms = rebuild(phase,r,panel.index)
    longs = terms.loc[terms.date.isin(active),book.KEY+['weight']].rename(columns={'weight':'unit'}).assign(side=1)
    controls = {'CLEAR':reference(phase,'scenarios').set_index('date',verify_integrity=True),
                'CLEAR2':c.reference(phase,'scenarios').set_index('date',verify_integrity=True)}
    plans = {k:[] for k in arms}
    for q in controls.values():
        assert q.index.equals(active)
        np.testing.assert_array_equal(direction>0.,q.main_long)
        np.testing.assert_allclose(direction,q.score,rtol=1.e-4,atol=2.e-5)
    sells = {k:shorts(r,active,k,units) for k in PARENTS}
    old = units[units.side==1]
    for day,x in longs.groupby('date'):
        up = bool(direction[day]>0.)
        names,moves,last = legs.price_moves(day)
        assert last==pd.Timestamp(panel.at[day,'through'])
        orig = old[old.date==day]
        loss = legs.losses(x,names,moves,1)
        base = legs.losses(orig,names,moves,1)
        np.testing.assert_array_equal(x.symbol,orig.symbol)
        move = .5*np.abs(x.unit.to_numpy()-orig.unit.to_numpy()).sum()
        for k in PARENTS:
            short = sells[k]
            other = legs.losses(short[short.date==day],names,moves,-1)
            args = (up,float(panel.at[day,'trend']))
            parent = legs.hedge(*args,base,other)
            assert abs(controls[k].at[day,'hedge']-parent)<1.e-12
            if k not in arms:
                continue
            h = legs.hedge(*args,loss,other)
            plans[k].append(dict(date=day,arm=k,main_long=up,score=direction[day],original=parent,hedge=h,
                      long_target=1.-h if up else h,unit_move=move,hedge_change=abs(h-parent)))
    a,w = [c.reference(phase,'allocation'),reference(phase,'allocation')],[c.reference(phase,'intents'),reference(phase,'intents')]
    frames = []
    for k in PARENTS:
        parent = PARENTS[k]
        prev = pd.concat([old,sells[k]],ignore_index=True)
        alloc = pd.concat(a,ignore_index=True)
        alloc = alloc.loc[alloc.arm==parent]
        prior = pd.concat(w,ignore_index=True)
        prior = prior.loc[prior.arm==parent]
        tape = book.Tape(pd.read_parquet(book.frame_path(phase)),panel.index)
        np.testing.assert_allclose(tape.dense(prior),tape.dense(c.orders(prev,alloc)),atol=1.e-12,rtol=0.)
        if k not in arms:
            continue
        updated = pd.concat([longs,sells[k]],ignore_index=True)
        f = pd.DataFrame(plans[k]).set_index('date')
        frames.append(f.reset_index())
        matched = f.hedge.groupby(f.main_long).transform('mean')
        np.testing.assert_allclose(matched.groupby(f.main_long).sum(),f.hedge.groupby(f.main_long).sum(),rtol=0.,atol=1.e-12)
        for label,h in ((k,f.hedge),('MATCH_'+k,matched)):
            share = h.where(~f.main_long,1.-h).reindex(panel.index,fill_value=0.)
            alloc = book.decision(label,panel.active,share,'tail')
            a.append(alloc)
            w.append(c.orders(updated,alloc))
    return dict(allocation=pd.concat(a,ignore_index=True),intents=pd.concat(w,ignore_index=True),
                scenarios=pd.concat(frames,ignore_index=True),contributions=terms)


def summarize(q):
    phases = fixed.PHASES if q['selected'] else ('validation',)
    summary = {}
    for phase in phases:
        info = pd.read_parquet(OUT/f'{phase}_scenarios.parquet')
        weights = pd.read_parquet(OUT/f'{phase}_contributions.parquet')
        impact = {f:float(weights[f].abs().mean()) for f in linear.FIELDS}
        summary[phase] = dict(rows=len(weights),valid=int(weights.valid.sum()),
                   max_error=float(np.max(np.abs(weights.weight-weights.REAL))),mean_absolute=impact,
                   at_bound=int(((weights.weight<.025+1.e-12)|(weights.weight>.075-1.e-12)).sum()),
                   arms={k:dict(changed=int(g.unit_move.gt(1.e-12).sum()),guard=int(g.hedge_change.gt(1.e-12).sum()),
                         unit=float(g.unit_move.mean()),hedge=float(g.hedge_change.mean()))
                         for k,g in info.groupby('arm')})
    q['simpler'] = [k for k in q['selected'] if all(q[p+'_verdict'][k]['gates']['simpler'] for p in phases)]
    q['contributions'] = summary


if __name__=='__main__':
    cmd = sys.argv[1]
    if cmd=='publish':
        stages = dict(preflight=['ready.json'],**legs.trial.stages())
        stages['plan_validation'].append('validation_contributions.parquet')
        needs = fixed.NEEDS+[read(audit.run(k)/'jobs.json')[-1]['id'] for k in
                   ('day_root','plain_guard','root_kit','b0_origin','liquid_six')]
        publish(Path(__file__),sys.argv[2],inputs,stages,needs,protocol=PROTOCOL,
                deps=legs.trial.deps()+[Path(m.__file__) for m in (legs,p6,linear)])
    elif cmd=='preflight':
        paths = inputs()
        r,live = book.roster('validation')
        terms = rebuild('validation',r,live.index)
        save(OUT/'ready.json',dict(inputs=len(paths),rows=len(terms),max_error=float(np.max(np.abs(terms.weight-terms.REAL)))))
    else:
        legs.LegTrial(PARENTS,design,REFS,('validation_contributions.parquet',)).run(cmd,summarize)

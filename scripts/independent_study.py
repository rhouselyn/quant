"""Conditional replacement end-to-end. The controls never enter the new decision engine."""
from pathlib import Path
from itertools import islice
import json
import sys

import numpy as np
import pandas as pd

import holding_stress as stress
import hybrid_decision as core
import hybrid_guard_trial as guard
import hybrid_portfolio as book
import hybrid_scenarios as fixed
import independent_portfolio as policy
import risk_decision as risk
import run_brier_switch as trained
from hybrid_persistent import ROOT,O,OUT,read,save,sha,publish


ARCH = ROOT/'docs/evidence'
CONTROL = ARCH/'20261213_policy_rebuild'
ORIGINAL = O/'net_exposure_v1/a001'
REFERENCES = ('BASE','TAIL','BUDGET','JOINT','TREND')
PAIR = dict(XTAIL='TAIL',XBUDGET='BUDGET',XJOINT='JOINT',XTREND='TREND',XVOTE='TREND')
MODULES = (stress,stress.limits,core,guard,policy,risk,trained,trained.model)


def losses(seq,prices):
    panel = stress.Scenarios(prices)
    q = {}
    for obs in seq:
        if not obs.active:
            continue
        a,b = core.sleeves(obs,'BUDGET')[:2]
        item = dict(date=obs.date)
        for side,leg,key in ((1,a,'long'),(-1,b,'short')):
            basket = pd.DataFrame(dict(symbol=list(leg),tail=list(leg.values()),side=side))
            loss,missing,end = panel.stress(pd.Timestamp(obs.date),basket,'tail')
            stamp = str(panel.calendar[end-1].date())
            assert stamp<=obs.date and item.get('through',stamp)==stamp
            item.update(through=stamp)
            item[key] = loss[:,0].tolist()
        q[obs.date] = item
    return q


def main(entry,matched=False):
    """Both registrations use the same frozen budget and risk rule, with distinct upstream gates."""
    upstream = 'matched_loss' if matched else 'brier_switch'
    suffix = 'matched_portfolio' if matched else 'brier_portfolio'
    assert entry.stem=='run_'+suffix
    PROTOCOL = ROOT/f'docs/research_20261214_{suffix}_protocol.md'
    HEAD = ARCH/('20261214_'+upstream)
    CHECK = ARCH/('20261214_matched_explanation' if matched else '20261214_head_explanation')

    def selection():
        dest = O/(upstream+'_v1')/read(HEAD/'manifest.json')['attempt']
        assert sha(HEAD/'summary.json')==sha(dest/'summary.json')==read(HEAD/'archive.json')['summary.json']
        report = read(HEAD/'summary.json')
        if not report['compatible']:
            raise ValueError('No compatible independent head. Do not publish the dependent study.')
        key = report['compatible'][0]
        if matched:
            assert key==report['primary']==next(k for k in ('SQUARE','ROOT','PROB') if k in report['compatible'])
        else:
            assert report['selected']==[key]
        assert key in report['selected'] and all(report[p+'_verdict'][key]['compatible'] for p in fixed.PHASES)
        check = read(CHECK/'check.json')
        assert check['checked']['validation_'+key]==140 and check['checked']['test_'+key]==295
        return key,dest


    def inputs():
        key,dest = selection()
        paths = trained.inputs()+fixed.parent(ORIGINAL,'net_exposure',['weekly','allocation','intents'])
        paths += book.locked(dest/'summary.json',*(dest/f'{p}_{k}.parquet' for p in fixed.PHASES
                                            for k in ('weekly','scenarios','allocation','intents')))
        for folder,files in [(HEAD,['manifest.json','summary.json','receipts.json',*[f'fit_{s}.json' for s in trained.SEEDS]]),
                             (CHECK,['check.json','head_contributions.csv']),
                             (CONTROL,['validation_observations.jsonl','continuous_observations.jsonl','receipts.json'])]:
            paths.append(folder/'archive.json')
            for name in files:
                assert sha(folder/name)==read(folder/'archive.json')[name]
                paths.append(folder/name)
        for m in [trained,trained.model]:
            p = Path(m.__file__)
            assert sha(p)==sha(dest/'source'/p.name)
        return paths+[ROOT/f'docs/research_20261214_{upstream}_results.md',
                      ROOT/'docs/research_20261214_brier_portfolio_protocol.md']


    def read_market(phase,n):
        key = 'validation' if phase=='validation' else 'continuous'
        with (CONTROL/(key+'_observations.jsonl')).open(encoding='utf-8-sig') as f:
            for line in islice(f,n):
                item = json.loads(line)
                raw = policy.Market.pretrade(item)
                prior = item.pop('old_long')
                assert raw==policy.Market.pretrade(item)==policy.Market.pretrade(dict(**item,old_long=not prior))
                yield raw


    def inputs_by_date(phase,seq):
        key,folder = selection()
        days = pd.DatetimeIndex([q.date for q in seq if q.active])
        fits = {seed:read(HEAD/f'fit_{seed}.json') for seed in trained.SEEDS}
        signals = trained.independent(phase,days,[key],fits)
        locked = pd.read_parquet(folder/f'{phase}_scenarios.parquet')
        reference = locked.loc[locked.arm==key].reset_index(drop=True)
        if matched:
            assert (reference.long_target==signals.choose_long.astype(float)).all()
            reference = reference.drop(columns='long_target')
        pd.testing.assert_frame_equal(reference,signals,check_exact=True)
        return {str(r.date.date()):[float(getattr(r,f'score_{s}')) for s in trained.SEEDS]
                for r in signals.itertuples(index=False)}


    def design(phase,arms):
        key,folder = selection()
        seq = list(read_market(phase,153 if phase=='validation' else 295))
        active = pd.Series([r.active for r in seq],index=pd.DatetimeIndex([r.date for r in seq],name='date'))
        assert active.equals(book.roster(phase)[1])
        z = inputs_by_date(phase,seq)
        prices = stress.close_panel(active.index[0],active.index[-1])
        shocks = losses(seq,prices)
        first = seq[:48]
        short = losses(first,prices.loc[:pd.Timestamp(first[-1].date)])
        for k,item in short.items():
            assert item==shocks[k]
        values = list(policy.replay(seq,z,shocks))
        assert values[:len(first)]==list(policy.replay(first,{k:z[k] for k in short},short))
        traces,orders = [],[]
        for row,plans in values:
            if not row.active:
                assert not plans
                continue
            dt = pd.Timestamp(row.date)
            for arm in (*policy.LAYERS,*arms):
                positions,status = plans[arm]
                traces.append(dict(date=dt,arm=arm,z42=z[row.date][0],z43=z[row.date][1],z44=z[row.date][2],**status))
                orders.extend((dt,arm,s,k,w) for (s,k),w in positions.items())
        detail = pd.DataFrame(traces)
        proposed = pd.DataFrame(orders,columns=['date','arm','side','symbol','target'])
        def controls(folder,names,label):
            g = pd.read_parquet(folder/f'{phase}_{label}.parquet')
            return g[g.arm.isin(names)]
        allocated = [controls(ORIGINAL,REFERENCES,'allocation'),controls(folder,[key],'allocation')]
        intents = [controls(ORIGINAL,REFERENCES,'intents'),controls(folder,[key],'intents'),proposed]
        head = allocated[1].set_index('date').long_target.loc[active]
        for arm in (*policy.LAYERS,*arms):
            d = detail[detail.arm==arm].set_index('date')
            np.testing.assert_array_equal(d.choose_long,head.astype(bool))
            share = d.hedge.where(~d.choose_long,1.-d.hedge).reindex(active.index,fill_value=0.)
            allocated.append(book.decision(arm,active,share,'tail'))
            if arm in arms:
                name = 'MATCH_'+arm
                avg = d.hedge.groupby(d.choose_long).transform('mean')
                np.testing.assert_allclose(d.hedge.groupby(d.choose_long).sum(),avg.groupby(d.choose_long).sum(),
                                           atol=1.e-12,rtol=0)
                share = avg.where(~d.choose_long,1.-avg).reindex(active.index,fill_value=0.)
                allocated.append(book.decision(name,active,share,'tail'))
                rows = []
                for obs in seq:
                    if obs.active:
                        dt = pd.Timestamp(obs.date)
                        target = policy.positions(core.sleeves(obs,'BUDGET')[:2],bool(head.loc[dt]),float(avg.at[dt]))
                        rows.extend((dt,name,s,k,w) for (s,k),w in target.items())
                intents.append(pd.DataFrame(rows,columns=proposed.columns))
        return dict(scenarios=detail,allocation=pd.concat(allocated,ignore_index=True),
                    intents=pd.concat(intents,ignore_index=True))


    def preflight():
        inputs()
        q = design('validation',policy.RULES)
        assert all(q['scenarios'].arm.eq(k).sum()==140 for k in (*policy.LAYERS,*policy.RULES))
        assert policy.consensus([1.,1.,1.])==(1.,0.) and policy.consensus([1.,0.,-1.])==(0.,1.)
        save(OUT/'ready.json',dict(selection=selection()[0],paths=fixed.review.check(),rules=policy.RULES))


    def decide(phase,res,arms):
        return {key:guard.gate(phase,key,res) for key in arms}


    def selected():
        c = read(OUT/'choice.json')
        assert all(sha(OUT/name)==val for name,val in c['files'].items())
        v = decide('validation',read(OUT/'validation.json'),policy.RULES)
        assert c['selected']==[k for k,s in v.items() if s['full'] or s['watch']]
        return c['selected']


    def settle(phase):
        key,folder = selection()
        arms,plans = fixed.check_lock(phase,design)
        refs = {k:ORIGINAL for k in REFERENCES}
        refs[key] = folder
        pairs = [(k,s) for k in [*policy.LAYERS,*arms,*['MATCH_'+a for a in arms]] for s in ['BASE','TAIL',key]]
        pairs += [(k,PAIR[k]) for k in [*policy.LAYERS,*arms]]+[('XBUDGET','XTAIL')]
        pairs += [(k,'MATCH_'+k) for k in arms]+[(k,'XBUDGET') for k in arms]
        pairs += [(k,'XJOINT') for k in arms if k!='XJOINT' and 'XJOINT' in arms]
        if all(k in arms for k in ('XTREND','XVOTE')):
            pairs.append(('XVOTE','XTREND'))
        data = fixed.replay(phase,plans,refs,list(dict.fromkeys(pairs)))
        data['verdict'] = decide(phase,data,arms)
        data['diagnostics'] = {}
        for k,v in plans['scenarios'].groupby('arm'):
            data['diagnostics'][k] = dict(hedged=int(v.hedge.gt(0).sum()),mean=float(v.hedge.mean()),
                added=int((v.hedge-v.floor>1.e-12).sum()),split=int(v.disagreement.gt(1.e-12).sum()))
        save(OUT/f'{phase}.json',data)
        if phase=='validation':
            passed = [k for k,q in data['verdict'].items() if q['full'] or q['watch']]
            save(OUT/'choice.json',dict(selected=passed,files={n:sha(OUT/n) for n in
                        ('validation.json','validation_lock.json','validation_weekly.parquet')}))
            print('eligible for historical inspection',passed,flush=True)


    def plan(phase):
        arms = policy.RULES if phase=='validation' else selected()
        if arms:
            fixed.seal(phase,arms,design(phase,arms))
        else:
            save(OUT/'test_lock.json',dict(skipped=True))


    def history():
        if selected():
            assert read(OUT/'test_lock.json')['arms']==selected()
            settle('test')
        else:
            assert read(OUT/'test_lock.json')['skipped']
            save(OUT/'test.json',dict(skipped=True))


    def report():
        arms = selected()
        phases = fixed.PHASES if arms else ('validation',)
        if not arms:
            assert read(OUT/'test.json')['skipped'] and not (OUT/'test_weekly.parquet').exists()
        data = fixed.gather(phases)
        for phase in phases:
            for k in ('verdict','diagnostics'):
                data[phase+'_'+k] = read(OUT/f'{phase}.json')[k]
        data.update(selected=arms,head=selection()[0])
        for gate in ('full','watch','material'):
            data[gate] = [k for k in arms if all(data[p+'_verdict'][k][gate] for p in phases)]
        save(OUT/'summary.json',data)
        print('confirmed',data['full'],data['watch'],flush=True)



    stage = sys.argv[1]
    if stage=='publish':
        steps = dict(preflight=['ready.json'],plan=['validation_lock.json','validation_scenarios.parquet',
                 'validation_intents.parquet','validation_allocation.parquet'],
                 validation=['validation.json','validation_weekly.parquet','validation_intervals.parquet',
                             'validation_years.parquet','choice.json'],
                 conditional=['test_lock.json'],history=['test.json'],report=['summary.json'])
        needs = [*fixed.NEEDS,'net_exposure_a001_report','policy_rebuild_a001_report',
                 'direction_head_a001_history',f'{upstream}_{selection()[1].name}_report']
        publish(entry,sys.argv[2],inputs,steps,needs,protocol=PROTOCOL,
                deps=fixed.deps()+[Path(__file__)]+[Path(m.__file__) for m in MODULES])
    else:
        dict(preflight=preflight,plan=lambda:plan('validation'),validation=lambda:settle('validation'),
             conditional=lambda:plan('test'),history=history,report=report)[stage]()

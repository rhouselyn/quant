"""Freeze supplemental ROOT targets using pre-12/14 data only. No P&L or execution inputs."""
from dataclasses import asdict
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

import run_december_lock as earlier
import run_sync_guard as sync
from hybrid_persistent import ROOT,O,OUT,sha,save,read,publish

t,h = earlier.t,earlier.h
core,dual = sync.core,sync.strategy
PROTOCOL = ROOT/'docs/research_20261214_dual_lock_protocol.md'
PRIVATE = OUT/'sealed'
OLD = O/'december_lock_v1/a002'
SYNC = O/'sync_guard_v1/a001'
ARMS = dual.RULES
CHECKS = ('ROOT','XBUDGET','XJOINT','XTREND')


def sources():
    spec,needs,paths = t.sources()
    assert earlier.now()<earlier.READY
    assert spec['head']=='ROOT' and spec==read(OLD/'summary.json')['spec']
    assert set(CHECKS)-set(spec['arms'])=={'XTREND'}
    paths += sync.inputs()
    paths += sync.common.signed('december_lock',OLD,['locked.json'])
    held = OLD/'sealed/targets.parquet'
    assert sha(held)==read(OLD/'summary.json')['files'][str(held.relative_to(OLD))]
    paths.extend([held,ROOT/'docs/research_20261214_sync_guard_protocol.md',
                  ROOT/'docs/research_20261214_december_lock_results.md',SYNC/'manifest.json'])
    frozen = read(SYNC/'manifest.json')['files']
    for m in (sync,*sync.MODULES):
        src = SYNC/'source'/Path(m.__file__).name
        assert sha(src)==sha(Path(m.__file__))==frozen[str(src)]
        paths.append(src)
    return paths,list(dict.fromkeys(needs+sync.NEEDS+['december_lock_a002_report']))


def extend(seq,bank,labels,extra):
    """Only the prefix in seq is materialized. No direction fields enter the market description."""
    cal = pd.DatetimeIndex(pd.read_parquet(t.study.stress.marks.CAL,columns=['trade_date']).trade_date)
    for j,row in enumerate(seq[295:],1):
        market = asdict(t.policy.Market.pretrade(asdict(row)))
        assert 'old_long' not in market and row.active
        loss = bank[row.date]
        end = cal.searchsorted(pd.Timestamp(row.date),side='right')
        sessions = cal[end-272:end].strftime('%Y-%m-%d').tolist()
        assert sessions[-1]==loss['through']<=row.date
        features = {'symbols':labels[j],**{f'x{s}':extra[s][j].tolist() for s in core.MEMBERS}}
        yield dict(version=core.VERSION,market=market,features=features,shock=dict(**loss,sessions=sessions))


def decide(market,models,previous):
    req = dict(**market,previous=previous)
    ans = dual.step(req,models)
    assert ans['active']
    status = ans['next_state']
    return ans,status


def rows_from_result(ans,request):
    day = pd.Timestamp(ans['date'])
    for name,orders in ans['targets'].items():
        for p in orders:
            yield day,name,p['side'],p['symbol'],p['weight']
    # These are control accounts. They do not enter either two-window decision.
    score = ans['decision']
    market = core.policy.Market.pretrade(request['market'])
    long = score['choose_long']
    for key in CHECKS:
        if key=='ROOT':
            e = core.policy.sleeves(market,'BASE')[:2]
            amount = 0.
        else:
            e = core.policy.sleeves(market,'BUDGET')[:2]
            amount = dict(XBUDGET=0.,XJOINT=ans['facts']['floor'],XTREND=ans['facts']['full_guard'])[key]
        for (side,symbol),w in core.policy.positions(e,long,amount).items():
            yield day,key,side,symbol,w


def pack(rows):
    return t.pack(pd.DataFrame(rows,columns=[*t.KEY,'target']))


def preflight():
    sources()
    assert read(t.DEC/'lock.json')['dates']==304
    assert len(t.observations())==304
    assert earlier.now()<earlier.READY
    save(OUT/'ready.json',dict(arms=ARMS,accounts=sha(OLD/'summary.json'),
          initial=sha(sync.KIT/'summary.json'),weekly=sha(t.SNAP/'snapshot/weekly.parquet')))


def generate():
    assert earlier.now()<earlier.READY
    seq = t.observations()
    bank = t.shocks(seq)
    extra,names = h.vectors()
    models = core.load_models(sync.KIT/'weights')
    previous = None
    rows = []
    ledger,review = {},[]
    for i,(case,ans) in enumerate(sync.cases('test')):
        assert seq[i].date==ans['date'] and ans['active']
        assert previous==case['previous']
        previous = ans['next_state']
        rows.extend(rows_from_result(ans,case))
        ledger[ans['date']] = ans
    assert i+1==295 and len(ledger)==295 and names[0]==case['features']['symbols']
    overlap = dict(**case)
    overlap['features'] = dict(symbols=names[0],**{f'x{s}':extra[s][0].tolist() for s in core.MEMBERS})
    a = dual.step(overlap,models)
    assert a['decision']['choose_long']==ans['decision']['choose_long']
    def scores(record):
        return np.array([q['score'] for q in record['decision']['heads']])
    np.testing.assert_allclose(scores(a),scores(ans),atol=2.e-5,rtol=1.e-4)
    delta = float(np.abs(scores(a)-scores(ans)).max())
    last = previous
    inputs = list(extend(seq,bank,names,extra))
    assert len(inputs)==9
    for item in inputs:
        ans,previous = decide(item,models,previous)
        rows.extend(rows_from_result(ans,item))
        ledger[ans['date']] = ans
        review.append(ans)
    assert len(ledger)==304 and list(ledger)==[z.date for z in seq]
    # A truncated price panel and a truncated request must lead to precisely the same decisions.
    prefix = t.shocks(seq[:303])
    for i,item in enumerate(extend(seq[:303],prefix,names,extra)):
        assert inputs[i]==item
        ans,last = decide(item,models,last)
        assert ans==review[i]
    assert i==7
    combined = pack(rows)
    targets = t.pack(combined[combined.arm.isin(ARMS)])
    digest = earlier.verify_orders(targets,dict(arms=list(ARMS)))
    PRIVATE.mkdir(exist_ok=True)
    save(PRIVATE/'targets.parquet',targets)
    save(PRIVATE/'extension.json',inputs)
    save(PRIVATE/'shadow.json',ledger[seq[294].date]['next_state'])
    saved = earlier.now()
    assert saved<earlier.READY
    spec = dict(head='ROOT',extra=list(CHECKS[1:]))
    prior_scores,_,_ = h.independent(seq,'ROOT')
    control = h.new_orders(seq,bank,prior_scores,spec)
    errors = h.compare_history(control,spec)
    errors['reconstruction'] = t.compare(control,combined[combined.arm.isin(CHECKS)])
    original = pd.read_parquet(OLD/'sealed/targets.parquet',filters=[('arm','in',list(CHECKS))])
    assert set(original.arm)==set(CHECKS)-{'XTREND'}
    errors['original'] = t.compare(original,control[control.arm.isin(original.arm.unique())])
    table = {str(p.relative_to(OUT)):sha(p) for p in PRIVATE.iterdir() if p.is_file()}
    assert len(table)==3
    save(OUT/'locked.json',dict(targets=digest,components=table,days=304,created=saved.isoformat(),
         before_open=bool(saved<earlier.OPEN),before_label=True,prefix=True,checks=errors,overlap_score=delta))
    print('supplement sealed',saved.isoformat(),'pre-trade dates',len(ledger),flush=True)


def report():
    lock = read(OUT/'locked.json')
    assert all(sha(OUT/p)==value for p,value in lock['components'].items())
    assert read(OUT/'ready.json')['accounts']==sha(OLD/'summary.json')
    targets = pd.read_parquet(PRIVATE/'targets.parquet')
    assert earlier.verify_orders(targets,dict(arms=list(ARMS)))==lock['targets']
    assert pd.Timestamp(lock['created'])<earlier.READY and pd.Timestamp(lock['created'])<=earlier.now()
    assert len(read(PRIVATE/'extension.json'))==9
    save(OUT/'summary.json',dict(**lock,files={**lock['components'],'locked.json':sha(OUT/'locked.json'),
             'ready.json':sha(OUT/'ready.json')}))
    print('verified',len(ARMS),'accounts, four clocks, no pricing',flush=True)


if __name__=='__main__':
    stage = sys.argv[1]
    if stage=='publish':
        paths,needs = sources()
        modules = (*t.MODULES,t,h,earlier,sync,sync.common,*sync.MODULES)
        deps = list(dict.fromkeys(t.fixed.deps()+sync.DEPS+[Path(m.__file__) for m in modules]))
        stages = dict(preflight=['ready.json'],generate=['locked.json','sealed/targets.parquet',
                      'sealed/extension.json','sealed/shadow.json'],report=['summary.json'])
        publish(Path(__file__),sys.argv[2],lambda:paths,stages,needs,deps=deps,protocol=PROTOCOL)
    else:
        dict(preflight=preflight,generate=generate,report=report)[stage]()

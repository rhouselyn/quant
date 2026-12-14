"""Frozen current-basket shock sequences and independent one-week order reconciliation."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

import hybrid_portfolio as book
import hybrid_scenarios as fixed
import holding_stress as stress
import policy_observations as obs
import risk_decision as risk
from hybrid_persistent import OUT,read,save,sha

PARENT = obs.source('policy_rebuild')
MAIN = obs.source('downside_guard')
NET = obs.source('net_exposure')
REFERENCES = ('BASE','TAIL','BUDGET','JOINT')


def passed():
    selected = []
    for tag,folder in (('TREND',MAIN),('NET',NET),('CLEAN',NET),('SCALED',NET)):
        log = read(folder/'summary.json')
        if tag not in log['selected']:
            continue
        if all(log[p+'_verdict'][tag]['full'] or log[p+'_verdict'][tag]['watch'] for p in ('validation','test')):
            selected.append(tag)
    assert selected==list(risk.VALID)
    return selected


def inputs():
    files = obs.inputs()
    files += obs.documents('policy_rebuild',[p+'_'+k for p in obs.PHASES for k in
                           ('observations.jsonl','weekly.parquet','decisions.parquet','intents.parquet','lock.json')])
    for tag in ('downside_guard','net_exposure'):
        files += obs.documents(tag,[p+'_'+k+'.parquet' for p in fixed.PHASES
                                    for k in ('intents','scenarios','allocation','weekly')])
    for module,folder in ((stress,MAIN),(obs.policy,PARENT),(obs,PARENT)):
        file = Path(module.__file__)
        frozen = folder/'source'/file.name
        files += book.locked(folder/'manifest.json',frozen)
        assert sha(frozen)==sha(file)
    passed()
    return files


def observations(phase):
    path = PARENT/f'{phase}_observations.jsonl'
    assert sha(path)==read(PARENT/f'{phase}_lock.json')['fingerprints'][path.name]
    seq = [obs.policy.Observation(**json.loads(q)) for q in path.read_text('utf8').splitlines()]
    assert len(seq)==(153 if phase=='validation' else 302)
    assert all(pd.Timestamp(t.date)<=obs.END for t in seq)
    return seq


def build_shocks(seq,extension):
    assert seq
    original = stress.marks.RAW,stress.marks.HFQ
    try:
        if extension:
            stress.marks.RAW,stress.marks.HFQ = obs.Q1/'raw.parquet',obs.Q1/'hfq.parquet'
        panel = stress.close_panel(pd.Timestamp(seq[0].date),pd.Timestamp(seq[-1].date))
    finally:
        stress.marks.RAW,stress.marks.HFQ = original
    sc = stress.Scenarios(panel)
    data = []
    for item in seq:
        row = dict(date=item.date,fingerprint=risk.fingerprint(item),through='',main='[]',other='[]')
        if item.active:
            buy,sell,*_ = obs.policy.sleeves(item,'JOINT')
            for s,leg in [(1,buy),(-1,sell)]:
                g = pd.DataFrame(dict(symbol=list(leg),side=s,tail=list(leg.values())))
                losses,_,end = sc.stress(pd.Timestamp(item.date),g,'tail')
                last = str(sc.calendar[end-1].date())
                assert last<=item.date and row['through'] in ('',last)
                row['through'] = last
                kind = 'main' if (s==1)==item.old_long else 'other'
                row[kind] = json.dumps(losses[:,0].tolist(),separators=(',',':'),allow_nan=False)
        data.append(row)
    return data


def generate(phase,shocks):
    seq = observations(phase)
    decisions,targets = [],[]
    for d in risk.replay(seq,risk.inputs(shocks.to_dict('records')),passed()):
        holdings = [[s,symbol,w] for (s,symbol),w in sorted(d.orders.items())]
        date = pd.Timestamp(d.date)
        decisions.append(dict(date=date,arm=d.policy,**d.facts,
                              orders=json.dumps(holdings,separators=(',',':'),allow_nan=False)))
        targets.extend([date,d.policy,*r] for r in holdings)
    ds = pd.DataFrame(decisions)
    intent = pd.DataFrame(targets,columns=['date','arm','side','symbol','target'])
    assert not intent.duplicated(['date','arm','symbol','side']).any()
    return ds,intent


def plan(phase):
    seq = observations(phase)
    split = 153 if phase=='validation' else 295
    q = build_shocks(seq[:split],False)
    if phase=='continuous':
        assert pd.Timestamp(seq[294].date)==obs.ORIGINAL and pd.Timestamp(seq[-1].date)==obs.END
        q.extend(build_shocks(seq[split:],True))
    frame = pd.DataFrame(q)
    decisions,intents = generate(phase,frame)
    sub = 'validation' if phase=='validation' else 'test'
    checks = {}
    for k in passed():
        folder = MAIN if k=='TREND' else NET
        archive = pd.read_parquet(folder/f'{sub}_intents.parquet')
        v = intents[intents.arm.eq(k)].loc[intents.date.le(obs.ORIGINAL)]
        old = archive[archive.arm.eq(k)]
        checks[k] = obs.compare(v,old)
        sc = pd.read_parquet(folder/f'{sub}_scenarios.parquet')
        p = sc[sc.arm.eq(k)].set_index('date')
        new = decisions[(decisions.arm==k)&(decisions.active)&(decisions.date<=obs.ORIGINAL)].set_index('date')
        assert new.index.equals(p.index) and (new.through==p.through.dt.strftime('%Y-%m-%d')).all()
        for field,key in [('floor','floor'),('observed','before'),('ceiling','limit'),
                          ('hedge','other' if k=='TREND' else 'hedge')]:
            np.testing.assert_allclose(new[field],p[key],atol=1e-11,rtol=0)
    files = {}
    for key,x in [('decisions',decisions),('intents',intents),('shocks',frame)]:
        file = OUT/f'{phase}_{key}.parquet'
        save(file,x)
        files[file.name] = sha(file)
    save(OUT/f'{phase}_lock.json',dict(files=files,checks=checks,selected=passed(),days=len(seq)))
    print('locked',phase,checks,flush=True)


def frozen(phase):
    proof = read(OUT/f'{phase}_lock.json')
    assert proof['selected']==passed()
    assert all(sha(OUT/k)==v for k,v in proof['files'].items())
    frame = pd.read_parquet(OUT/f'{phase}_shocks.parquet')
    ds,w = generate(phase,frame)
    for k,f in [('decisions',ds),('intents',w)]:
        pd.testing.assert_frame_equal(f,pd.read_parquet(OUT/f'{phase}_{k}.parquet'),check_exact=True)
    prior = [pd.read_parquet(PARENT/f'{phase}_{k}.parquet') for k in ('decisions','intents')]
    return tuple(pd.concat([a[a.arm.isin(REFERENCES)][cols],b[cols]],ignore_index=True)
                 for a,b,cols in zip(prior,[ds,w],[['date','arm','long','short'],list(w.columns)]))

"""Freeze ten sets of directions and intents, settle through Nov 27, leave Dec 4 and Dec 11 sealed."""
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

import december_scoring as score
import hybrid_portfolio as book
from hybrid_persistent import O, OUT, ROOT, read, save, sha, publish

DAYS = score.DAYS


def lock():
    data = read(OUT/'lock.json')
    assert data['dates']==304 and all(sha(OUT/k)==v for k,v in data['files'].items())
    assert data['arms']==read(OUT/'ready.json')['arms']
    return data


def execute():
    lock()
    sys.path[:0] = [str(score.EXE/'scripts'),str(score.EXE/'src')]
    os.chdir(ROOT)
    import build_dataset_replay_inputs as raw
    import evaluate_dataset_three_year as ev
    cutoff = pd.Timestamp('2026-12-12')
    filters = [('date','>=',pd.Timestamp('2025-10-01'))]
    cols = ['date','symbol','open','close']
    rt = pd.read_parquet(score.SOURCE/'raw.parquet',columns=cols+['volume'],filters=filters)
    hf = pd.read_parquet(score.SOURCE/'hfq.parquet',columns=cols,filters=filters)
    market = pd.DatetimeIndex(pd.read_parquet(score.CAL,columns=['trade_date']).trade_date)
    tape = raw.execution_tape(rt,hf,market,cutoff)
    save(OUT/'opens.parquet',tape[tape.date>=DAYS[0]])
    ev.TEST_START = DAYS[0]
    frame,schedule,_ = ev.phase_proxy(score.SNAP,read(score.SNAP/'manifest.json'),OUT/'opens.parquet',
                                      OUT/'eligibility.parquet',phase='test')
    np.testing.assert_array_equal(schedule.date,DAYS[:8])
    prev = pd.read_parquet(score.P2/'execution.parquet').set_index(score.KEY).sort_index()
    now = frame.set_index(score.KEY).sort_index()
    pd.testing.assert_frame_equal(prev,now.loc[prev.index,prev.columns],check_dtype=False,atol=1e-12,rtol=0,
                                  check_exact=False)
    assert len(now)==580*8 and (frame.label_available_at.dropna()<cutoff.tz_localize('Asia/Shanghai')).all()
    assert frame.loc[frame.label_available_at.isna(),['long_r','short_r']].isna().all().all()
    save(OUT/'execution.parquet',frame)
    save(OUT/'execution.json',dict(sha256=sha(OUT/'execution.parquet'),prefix=len(prev),
                                   orders=sha(OUT/'lock.json'),mature=len(schedule)))
    print('tape',len(prev),'previous rows,',len(now),'now',flush=True)


def manual(intent,raw,fee,rate):
    # A sparse ledger with signed keys, independent of Tape.dense and Tape.replay.
    z = intent[intent.target.gt(0)].merge(raw,on=score.KEY,validate='many_to_one')
    rows = []
    prior = {}
    for day,g in z.groupby('date'):
        held,ret = {},{}
        for h in g.itertuples():
            if (h.long_entry if h.side==1 else h.short_entry):
                key = (h.side,h.symbol)
                held[key] = h.target
                v = h.long_r if h.side==1 else h.short_r
                ret[key] = v if np.isfinite(v) else 0.
        turn = sum(abs(held.get(x,0.)-prior.get(x,0.)) for x in sorted(held.keys()|prior.keys()))
        gross = sum(x[0]*a*ret[x] for x,a in held.items())
        long,short = [sum(a for x,a in held.items() if x[0]==side) for side in (1,-1)]
        cost = fee*turn/10000
        days = (g.exit_at.iloc[0]-g.entry_at.iloc[0]).total_seconds()/86400
        borrow = days*rate*short/365
        net = gross-cost-borrow
        rows.append(dict(date=day,net=net,gross_ret=gross,turnover=turn,trading_cost=cost,borrow_cost=borrow,
                         long_w=long,short_w=short))
        prior = {key:w*(1+ret[key])/(1+net) for key,w in held.items()}
    return pd.DataFrame(rows)


def settle():
    stamped = lock()
    execution = read(OUT/'execution.json')
    assert sha(OUT/'execution.parquet')==execution['sha256'] and sha(OUT/'lock.json')==execution['orders']
    ext = pd.read_parquet(OUT/'execution.parquet')
    raw = pd.read_parquet(book.frame_path('test'),columns=ext.columns.tolist())
    old,active = book.roster('test')
    dates = active.index.append(DAYS[1:8])
    assert len(dates)==302 and dates[-1]==DAYS[7]
    allrows = pd.concat([raw[raw.date<=DAYS[0]],ext[ext.date>DAYS[0]]],ignore_index=True)
    tape = book.Tape(allrows,dates)
    assert (tape.schedule.exit_at.max().date().isoformat()=='2026-12-07')
    targets = pd.read_parquet(OUT/'targets.parquet')
    allocation = pd.read_parquet(OUT/'allocation.parquet')
    prior = pd.read_parquet(score.S2/'weekly.parquet')
    risk = pd.read_parquet(score.H/'weekly.parquet')
    records,checks = [],{}
    for arm in stamped['arms']:
        a = allocation.loc[allocation.arm.eq(arm)&allocation.date.isin(dates)]
        intent = targets[targets.arm.eq(arm)&targets.date.isin(dates)].drop(columns='arm')
        assert list(a.date)==list(dates) and len(intent)==len(dates)*30
        target = tape.dense(intent)
        np.testing.assert_allclose(target.sum(2),a[['long_target','short_target']],atol=1e-12,rtol=0)
        for fee,rate in book.COSTS:
            w = tape.replay(target,fee,rate)
            base = risk if arm=='QUORUM' else prior
            ref = base[base.arm.eq(arm)&base.fee.eq(fee)]
            assert len(ref)==(295 if arm=='QUORUM' else 301)
            checks[f'{arm}_{fee}_prior'] = book.assert_same(w.iloc[:len(ref)],ref)
            checks[f'{arm}_{fee}_independent'] = book.assert_same(w,manual(intent,allrows,fee,rate))
            stress = tape.replay(target,fee,rate,penalty=.2)
            records.append(w.assign(arm=arm,fee=fee,net_missing20=stress.net.to_numpy(),
                       long_target=a.long_target.to_numpy(),short_target=a.short_target.to_numpy()))
            print('verified',arm,fee,'ledger',flush=True)
    save(OUT/'weekly.parquet',pd.concat(records,ignore_index=True))
    save(OUT/'checks.json',checks)

def report():
    data = lock()
    w = pd.read_parquet(OUT/'weekly.parquet')
    results = dict(metrics=book.compare(w))
    for n in [1,6,7]:
        out = []
        for (k,f),v in w.groupby(['arm','fee']):
            segment = v[v.date.isin(DAYS[1:7])] if n==6 else v.iloc[-n:]
            assert len(segment)==n
            nav = np.r_[1.,(1+segment.net.to_numpy()).cumprod()]
            out.append(dict(arm=k,fee=int(f),weeks=n,compound=float(nav[-1]-1),bp=float(segment.net.mean()*1e4),
                            turn=float(segment.turnover.mean()),dd=float(1-(nav/np.maximum.accumulate(nav)).min())))
        results['added'+str(n)] = out
    seal = pd.read_parquet(OUT/'sealed.parquet')
    sel = seal[seal.date.eq(DAYS[7])]
    seen = sel.loc[sel.arm.eq('BASE')&sel.target.gt(0),'side'].unique()
    assert len(seen)==1
    obs = {(r['arm'],r['fee']):r['compound'] for r in results['added1']}
    results['opportunity'] = 'long' if seen[0]==1 else 'short'
    results['passed'] = all(obs['TAIL',f]>obs['BASE',f] for f,_ in book.COSTS) if seen[0]==1 else None
    results['orders'] = data
    results['files'] = {p.name:sha(p) for p in OUT.iterdir() if p.suffix in ('.parquet','.json')
                        and p.name not in ('manifest.json','jobs.json','summary.json')}
    save(OUT/'summary.json',results)
    print('new settled week',results['opportunity'],'primary',results['passed'],flush=True)


FIRST = O/'december_book_v1/a001'
RECOVERY = ROOT/'docs/evidence/20261213_december_book_recovery/a001.json'
REUSED = ('known.json','eligibility.parquet','linear/execution.parquet','linear/execution.json',
          'short/execution.parquet','short/execution.json')


def recovery_inputs():
    receipt = read(RECOVERY)
    assert receipt['manifest']==sha(FIRST/'manifest.json') and receipt['jobs_hash']==sha(FIRST/'jobs.json')
    for stage in ('preflight','known'):
        item = receipt['receipts']['december_book_a001_'+stage]
        assert item['receipt']['exit_code']==0 and item['state']['state']=='done'
        assert item['state']['job_digest']==item['receipt']['job_digest']
        assert all(sha(FIRST/k)==v for k,v in item['outputs'].items())
    known = read(FIRST/'known.json')
    assert sha(FIRST/'eligibility.parquet')==known['eligibility']
    for leg in ('short','linear'):
        assert sha(FIRST/leg/'execution.parquet')==known['frame']==read(FIRST/leg/'execution.json')['frame']
    return [RECOVERY,FIRST/'manifest.json',FIRST/'jobs.json',FIRST/'ready.json',
            *[FIRST/f for f in REUSED]]


def resume():
    import shutil
    recovery_inputs()
    for p,h in read(FIRST/'manifest.json')['files'].items():
        assert sha(Path(p))==h,p
    score.validate()
    assert read(OUT/'ready.json')==read(FIRST/'ready.json')
    for name in REUSED:
        target = OUT/name
        target.parent.mkdir(exist_ok=True)
        temp = target.with_suffix(target.suffix+'.tmp')
        shutil.copyfile(FIRST/name,temp)
        assert sha(temp)==sha(FIRST/name)
        temp.replace(target)
    print('a001 pre-trade inputs verified and restored',flush=True)


def launch():
    stages = dict(preflight=['ready.json'],known=['known.json','eligibility.parquet','linear/execution.parquet',
                  'short/execution.parquet'],legacy=['old.json','old/complete.json','old/built.json'],
                  signals=['directions.json','directions.parquet'],long=['b0.json','b0.parquet'],
                  linear=['p6.json','p6.parquet'],t2=['t2.json','t2.parquet'],plan=['lock.json','allocation.parquet',
                  'signals.parquet','targets.parquet','sealed.parquet'],execute=['execution.parquet','execution.json'],
                  settle=['checks.json','weekly.parquet'],report=['summary.json'])
    prev = ['q1_december_a001_verify','legacy_extension_a001_verify','b0_weight_extension_a002_replay',
            'p6_reference_extension_a002_replay','tail_t2_extension_a002_report','horizon_history_a001_report',
            'sleeve_factorial_a001_report','market_bar_a001_build','side_experts_a001_history']
    deps = [Path(score.__file__),Path(book.__file__),score.BUNDLE,
            *[Path(__file__).with_name(n) for n in ['december_legacy.py','run_horizon_mandate.py','run_scenario_budget.py']]]
    inputs = score.inputs
    if sys.argv[2]=='a002':
        stages = dict(resume=['ready.json',*REUSED],
                      **{k:v for k,v in stages.items() if k not in ('preflight','known')})
        prev.append('december_book_a001_known')
        deps.append(ROOT/'docs/research_20261213_december_book_recovery.md')
        inputs = lambda:score.inputs()+recovery_inputs()
    publish(Path(__file__),sys.argv[2],inputs,stages,prev,deps=deps,protocol=score.PROTOCOL,
            packages=['scikit-learn'])


if __name__=='__main__':
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    {'publish':launch,'preflight':score.validate,'resume':resume,'known':score.known,'legacy':score.legacy,
     'signals':score.signals,'long':score.long_side,'linear':score.linear,'t2':score.t2,'plan':score.plan,
     'execute':execute,'settle':settle,'report':report}[sys.argv[1]]()


"""Construct the frozen 304-week intent tape. No market observations past 11 December."""
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

import hybrid_portfolio as book
import hybrid_scenarios as fixed
import independent_study as study
import risk_observations as prior
from hybrid_persistent import O,OUT,ROOT,read,sha

obs,policy,core = prior.obs,study.policy,study.core
DEC = obs.source('december_book')
SNAP = obs.Q1
ARCH = ROOT/'docs/evidence'
BASES = ('BASE','TAIL','T2','TAIL_T2','QUORUM')
GUARDS = ('BUDGET','JOINT','TREND','SCALED')
WINDOW = pd.date_range('2026-10-09','2026-12-11',freq='W-FRI')
CUT = WINDOW[7]
NEXT = WINDOW[8]
CLOSE = WINDOW[9]
ELIG = ROOT/'data/margin_eligibility/2026Q3.json'
PARENT = O/'p6_reference_extension_v1/a001/source/rank_risk_parent.py'
KEY = ['date','arm','side','symbol']
TIMING = ARCH/'20261214_bce_transfer'
CONTROL = ARCH/'20261214_risk_rebuild'
CHECK = ARCH/'20261214_matched_explanation'
MATCH = ARCH/'20261214_matched_loss'
PORT = ARCH/'20261214_matched_portfolio'
REFERENCE = O/'risk_rebuild_v1'/read(CONTROL/'manifest.json')['attempt']
MODULES = (*study.MODULES,study,prior,obs)


def signed(tag):
    report = ROOT/f'docs/research_20261214_{tag}_results.md'
    # At execution use only the artifacts visible at publication, even if other studies have since run.
    if Path(__file__).parent.name=='source':
        return str(report) in read(OUT/'manifest.json')['files']
    return report.is_file()


def verified(folder,names):
    hashes = read(folder/'archive.json')
    for name in names:
        assert sha(folder/name)==hashes[name],name
    return [folder/'archive.json',*[folder/n for n in names]]


def sources():
    spec = dict(head=None,role=None,extra=[],arms=[*BASES,*GUARDS])
    needs = [*fixed.NEEDS,*obs.dependencies(),'risk_rebuild_a002_report',
             'policy_rebuild_a001_report','downside_guard_a001_report','net_exposure_a001_report']
    files = prior.inputs()
    files += verified(CONTROL,['manifest.json','receipts.json','summary.json'])
    assert sha(REFERENCE/'summary.json')==sha(CONTROL/'summary.json')
    files += book.locked(REFERENCE/'summary.json',*(REFERENCE/f'continuous_{k}.parquet' for k in
                                                  ('intents','weekly','decisions','shocks')))
    files += book.locked(DEC/'summary.json',DEC/'sealed.parquet',DEC/'old.json')
    assert read(DEC/'lock.json')['arms']==list(BASES)
    files += book.locked(DEC/'summary.json',*[DEC/k for k in read(DEC/'lock.json')['files']])
    if signed('matched_loss'):
        files += verified(MATCH,['summary.json','manifest.json','receipts.json',
                                 *[f'fit_{s}.json' for s in study.trained.SEEDS]])
        files += [ROOT/'docs/research_20261214_matched_loss_results.md']
        summary = read(MATCH/'summary.json')
        spec['head'] = summary['primary'] or ('SQUARE' if 'SQUARE' in summary['selected'] else None)
        dest = O/'matched_loss_v1'/read(MATCH/'manifest.json')['attempt']
        needs.append('matched_loss_'+dest.name+'_report')
        if spec['head']:
            key = spec['head']
            spec['role'] = 'compatible' if summary['primary'] else 'failed_control'
            spec['arms'].append(key)
            files += verified(CHECK,['check.json','head_contributions.csv'])
            files += verified(TIMING,['baskets.csv'])
            assert read(CHECK/'check.json')['checked']['test_'+key]==295
            assert sha(MATCH/'summary.json')==sha(dest/'summary.json')
            files += book.locked(dest/'summary.json',dest/'test_scenarios.parquet',
                                  dest/'test_intents.parquet',dest/'test_weekly.parquet')
            files += study.trained.inputs()+book.locked(DEC/'manifest.json',ELIG,PARENT)
            assert sha(PARENT)==sha(book.PARENT)
            files += book.locked(DEC/'old.json',*[DEC/'old'/f's{s}.npz' for s in study.trained.SEEDS])
            if summary['primary'] and signed('matched_portfolio'):
                files += verified(PORT,['summary.json','manifest.json','receipts.json'])
                files += [ROOT/'docs/research_20261214_matched_portfolio_results.md']
                trial = read(PORT/'summary.json')
                port = O/'matched_portfolio_v1'/read(PORT/'manifest.json')['attempt']
                assert trial['head']==key and sha(port/'summary.json')==sha(PORT/'summary.json')
                needs.append('matched_portfolio_'+port.name+'_report')
                if trial['selected']:
                    spec['extra'] = [*policy.LAYERS,*[k for k in policy.RULES if k in trial['full']+trial['watch']]]
                    spec['arms'].extend(spec['extra'])
                    files += book.locked(port/'summary.json',port/'test_intents.parquet',port/'test_weekly.parquet')
    return spec,list(dict.fromkeys(needs)),files


def compare(a,b):
    def clean(frame):
        return frame.loc[frame.target.gt(0.)].set_index(KEY,verify_integrity=True).target.sort_index()
    x,y = clean(a),clean(b)
    assert x.index.equals(y.index)
    err = float(np.abs(x-y).max())
    assert err<1.e-12,err
    return err


def observation_tail():
    """Rebuild only the two eligible decision contexts, leaving returns and fills unopened."""
    z = pd.read_parquet(DEC/'signals.parquet',filters=[('date','>',CUT)],
                        columns=['date','old_long','trend','p_up']).set_index('date')
    assert list(z.index)==list(WINDOW[8:])
    b = pd.read_parquet(DEC/'b0.parquet',filters=[('date','>',CUT)])
    s = pd.read_parquet(DEC/'targets.parquet',columns=KEY,filters=[('date','>',CUT),('side','=',-1)])
    prob,trend,estimate,prior_value = obs.price_model(DEC/'market.parquet',SNAP/'snapshot/weekly.parquet',z,z.index)
    result = []
    for d in z.index:
        long = b.loc[b.date==d].set_index('symbol').to_dict()['tail']
        short,alt = [s.loc[(s.date==d)&(s.arm==k),'symbol'].tolist() for k in ('BASE','T2')]
        symbols = sorted(set(long)|set(short)|set(alt))
        values = estimate.loc[d].reindex(symbols)
        forecast = values.fillna(dict(zip(values.columns,prior_value)))
        pairs = {k:[float(a),float(c)] for k,a,c in forecast.itertuples(name=None)}
        result.append(core.Observation(str(d.date()),True,bool(z.old_long.at[d]),long,short,alt,
                      float(prob.at[d]),float(trend.at[d]),pairs))
    return result


def observations():
    original = prior.observations('continuous')
    seq = original+observation_tail()
    assert len(seq)==304 and all(o.active for o in seq)
    ds = pd.DatetimeIndex([o.date for o in seq])
    assert ds.is_unique and ds.is_monotonic_increasing and ds[-10:].equals(WINDOW)
    assert ds[0]==pd.Timestamp('2021-01-08')
    return seq


def shocks(seq):
    # Physical long and short legs, without the old direction. Reuse audited price cutoffs.
    market = [policy.Market.pretrade(asdict(o)) for o in seq]
    out = {}
    for part,extended in [(market[:295],False),(market[295:],True)]:
        if not part:
            continue
        s = study.stress
        raw,hfq = s.marks.RAW,s.marks.HFQ
        try:
            if extended:
                s.marks.RAW,s.marks.HFQ = SNAP/'raw.parquet',SNAP/'hfq.parquet'
            prices = s.close_panel(pd.Timestamp(part[0].date),pd.Timestamp(part[-1].date))
        finally:
            s.marks.RAW,s.marks.HFQ = raw,hfq
        out.update(study.losses(part,prices))
    assert len(out)==len(seq)
    return out


def directional(seq,bank):
    for row in seq:
        q = bank[row.date]
        primary,opposite = (q['long'],q['short']) if row.old_long else (q['short'],q['long'])
        yield dict(date=row.date,through=q['through'],fingerprint=prior.risk.fingerprint(row),
                   main=primary,other=opposite)


def pack(frame):
    return frame.loc[frame.target.gt(0.),KEY+['target']].sort_values(KEY).reset_index(drop=True)


def old_orders(seq,bank):
    raw = pd.read_parquet(DEC/'targets.parquet')
    days = pd.DatetimeIndex([o.date for o in seq])
    raw = pack(raw[raw.date.isin(days)])
    assert set(raw.arm)==set(BASES)
    check = {}
    base = obs.compact(seq,['BASE','TAIL','TAIL_T2','BUDGET','JOINT'])[1]
    check['base'] = compare(base[base.arm.isin(BASES)],raw[raw.arm.isin(['BASE','TAIL','TAIL_T2'])])
    rows = []
    for d in prior.risk.replay(seq,directional(seq,bank),('TREND','SCALED')):
        rows.extend((pd.Timestamp(d.date),d.policy,s,sym,w) for (s,sym),w in d.orders.items())
    risk = pd.DataFrame(rows,columns=KEY+['target'])
    result = pack(pd.concat([raw,base[base.arm.isin(GUARDS)],risk],ignore_index=True))
    if len(seq)>=302:
        ref = pd.read_parquet(REFERENCE/'continuous_intents.parquet')
        check['guards'] = compare(result[(result.date<=CUT)&result.arm.isin(ref.arm.unique())],ref)
        p = pd.read_parquet(prior.PARENT/'continuous_intents.parquet')
        names = ['BASE','TAIL','TAIL_T2','BUDGET','JOINT']
        check['parent'] = compare(result[(result.date<=CUT)&result.arm.isin(names)],p[p.arm.isin(names)])
    return result,check

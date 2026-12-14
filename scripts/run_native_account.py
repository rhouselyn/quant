"""Self-selected accounts, trained without the legacy direction or stock lists."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

import native_eval as ev
import native_jobs as run
from native_jobs import ROOT,OUT,read,save,sha

PROTOCOL = ROOT/'docs/research_20261214_native_account_protocol.md'
SOURCE = run.stage_root('native_tokens')
ARMS = ('ALT','PAR','SEP','LALT','LPAR','LSEP')
SEEDS = (42,43,44)
ACCOUNTS = (*ev.REFS,*ARMS,*(k+'_H' for k in ARMS),*(k+'_G' for k in ARMS),'ALT_HALF','LALT_HALF',
            *(f'ALT_{s}' for s in SEEDS))
COMPARISONS = [(a,'BASE') for a in ACCOUNTS if a!='BASE']+[(k,'TAIL') for k in ARMS]
COMPARISONS += [(k,k+'_G') for k in ARMS]+[(k+'_G',k+'_H') for k in ARMS]
COMPARISONS += [('ALT',k) for k in ('PAR','SEP','LALT','ALT_HALF')]+[(k,'L'+k) for k in ('PAR','SEP')]
COMPARISONS += [('LALT',k) for k in ('LPAR','LSEP','LALT_HALF')]


def read_actions(period):
    lock = read(SOURCE/f'{period}_lock.json')
    assert all(sha(SOURCE/k)==v for k,v in lock['files'].items())
    assert tuple(lock['arms'])==ARMS and tuple(lock['seeds'])==SEEDS
    names = pd.read_parquet(SOURCE/f'{period}_orders.parquet')
    info = pd.read_parquet(SOURCE/f'{period}_predictions.parquet')
    keys = ['date','arm','seed']
    assert not names.duplicated(keys+['symbol']).any() and not info.duplicated(keys).any()
    assert set(names.arm)==set(ARMS)==set(info.arm)
    cal = pd.read_parquet(ev.PANEL/'calendar.parquet')
    f = cal[cal.phase.eq(period)&cal.date.ge(pd.Timestamp(lock['start']))]
    dates = pd.DatetimeIndex(f.date)
    assert len(dates)==lock['weeks']==(51 if period=='validation' else 295)
    assert len(names)==len(info)*30 and len(info)==len(ARMS)*len(SEEDS)*len(dates)
    with np.load(ev.PANEL/'inputs.npz',allow_pickle=False) as source:
        idx = dates.get_indexer(names.date)
        assert idx.min()>=0
        rows = f.row.to_numpy()[idx]
        cols = names['index'].to_numpy()
        np.testing.assert_array_equal(source['names'][cols],names.symbol)
        np.testing.assert_array_equal(source['dates'][rows],names.date)
        assert source['eligible_long'][rows,cols].all()
        allowed = source['eligible_short'][rows,cols]
        assert (allowed|names.side.eq(1).to_numpy()).all()
    assert np.array_equal(names.side,np.where(names.slot<20,1,-1))
    assert (names.groupby(keys).slot.nunique()==30).all()
    assert (names.groupby(keys+['side']).unit.sum()-1.).abs().max()<1.e-12
    assert np.max(np.abs(info.share-1./(1+np.exp(-2.*info.d.astype('d')-info.adjust.astype('d')-info['shift'].astype('d')))))<1.e-12
    v = names.merge(info,on=keys,how='left',validate='many_to_one')
    assert np.isfinite(v.share).all()
    np.testing.assert_allclose(v.target,v.unit*np.where(v.side==1,v.share,1.-v.share),rtol=0.,atol=1.e-12)
    return v,dates


def intent(v,account,how='actual'):
    n = v.seed.nunique()
    if how=='actual':
        target = v.target
    else:
        buy = v.side.eq(1)
        share = {'half':np.full(len(v),.5),'gate':v.share,'hard':v.d.gt(0.).astype(float)}[how]
        target = np.where(buy,share/20.,(1.-share)/10.)
    rows = v[ev.KEY].assign(target=target/n)
    return rows.groupby(ev.KEY,as_index=False).target.sum().assign(arm=account)


def make(period):
    v,dates = read_actions(period)
    frames = [ev.reference(period,dates)]
    for arm in ARMS:
        z = v[v.arm.eq(arm)]
        assert set(z.seed)==set(SEEDS)
        frames.extend((intent(z,arm),intent(z,arm+'_H','hard'),intent(z,arm+'_G','gate')))
        if arm in ('ALT','LALT'):
            frames.append(intent(z,arm+'_HALF','half'))
        if arm=='ALT':
            for seed in SEEDS:
                frames.append(intent(z[z.seed.eq(seed)],'ALT_'+str(seed)))
    return ev.combine(frames,dates,ACCOUNTS)


def diagnostics(period,tape):
    v,dates = read_actions(period)
    assert tape.dates.equals(dates)
    row = dates.get_indexer(v.date)
    col = tape.names.get_indexer(v.symbol)
    assert min(row.min(),col.min())>=0
    sel = (row,v.side.eq(-1).to_numpy(int),col)
    fill = tape.fill[sel]
    asset = tape.asset[sel]
    good = fill&np.isfinite(asset)
    asset = np.where(good,asset,0.)
    trade = v.side.to_numpy()*asset-.001-np.where(v.side.eq(-1),.0835*tape.days[row]/365.,0.)
    v['opportunity'] = np.where(fill,trade,0.)
    v['missed'] = ~fill
    v['valid_up'] = good
    v['asset_hit'] = good&(v.up.gt(0.).to_numpy()==(asset>0.))
    v['pos_gain'] = v.opportunity*(v.unit-np.where(v.side==1,.05,.1))
    v['applied'] = v.pos_gain*np.where(v.side==1,v.share,1.-v.share)
    ids = ['arm','seed','date']
    legs = v.groupby(ids+['side']).opportunity.mean().unstack('side')
    q = v.groupby(ids).agg(d=('d','first'),share=('share','first'),adjust=('adjust','first'),
            risk_shift=('shift','first'),missed=('missed','sum'),observed=('valid_up','sum'),
            asset_hit=('asset_hit','sum'),applied=('applied','sum'))
    q['buy'] = legs[1]
    q['sell'] = legs[-1]
    q['gap'] = q.buy-q.sell
    q['target'] = .5+.5*np.sign(q.gap)
    q['call'] = q.d.gt(0.).astype(float)
    q['correct'] = 1.-(q.call-q.target).abs()
    q['share_hit'] = 1.-(q.share.gt(.5).astype(float)-q.target).abs()
    q['direction_edge'] = (q.call-.5)*q.gap
    q['sizing_edge'] = (q.share-.5)*q.gap
    rows = []
    for (k,s),f in q.groupby(level=['arm','seed']):
        a,b = f.loc[f.target==1],f.loc[f.target==0]
        probability = 1./(1.+np.exp(-f.d.astype('d')))
        bal = (a.correct.mean()+b.correct.mean())/2. if len(a) and len(b) else None
        rows.append(dict(arm=k,seed=int(s),n=len(f),p_buy=float(f.target.mean()),hard_buy=int(f.call.sum()),
                    mean_share=float(f.share.mean()),sd_share=float(f.share.std()),hits=float(f.correct.mean()),
                    balanced=float(bal) if bal is not None else None,continuous_hits=float(f.share_hit.mean()),
                    brier=float(((probability-f.target)**2).mean()),
                    direction_bp=float(f.direction_edge.mean()*1.e4),sizing_bp=float(f.sizing_edge.mean()*1.e4),
                    tilted_bp=float(f.applied.mean()*1.e4),asset_hits=float(f.asset_hit.sum()/f.observed.sum()),
                    unfilled=int(f.missed.sum()),buy_bp=float(f.buy.mean()*1.e4),sell_bp=float(f.sell.mean()*1.e4)))
    save(OUT/f'{period}_decisions.parquet',q.reset_index())
    return rows


def settle(period):
    data = make(period)
    ev.verify(period,data)
    info,tape = ev.settle(period,data,COMPARISONS)
    info['diagnostics'] = diagnostics(period,tape)
    w = pd.read_parquet(OUT/f'{period}_weekly.parquet')
    info['covariance'] = {}
    for fee,_ in ev.book.COSTS:
        x = w[w.fee.eq(fee)].pivot(index='date',columns='arm',values='net')
        seeds = x[[f'ALT_{s}' for s in SEEDS]]
        combined = seeds.mean(1)
        den = x.ALT.var()
        parts = [float(seeds[k].cov(x.ALT)/den/len(SEEDS)) for k in seeds]
        extra = float((x.ALT-combined).cov(x.ALT)/den)
        assert abs(sum(parts)+extra-1.)<1.e-10
        info['covariance'][fee] = dict(seeds=parts,execution=extra,pooled_bp=float((x.ALT-combined).mean()*1e4))
    save(OUT/f'{period}.json',info)


def preflight():
    ev.review.check()
    periods = {}
    for phase in ev.PHASES:
        table = make(phase)
        assert len(ACCOUNTS)==len(set(ACCOUNTS))==25
        assert len(COMPARISONS)==len(set(COMPARISONS))
        assert set(sum((list(g) for g in COMPARISONS),[]))<=set(ACCOUNTS)
        periods[phase] = {k:len(v) for k,v in table.items()}
    save(OUT/'ready.json',dict(accounts=ACCOUNTS,pairs=COMPARISONS,sizes=periods))


def report():
    result = ev.collect(ACCOUNTS,'ALT')
    for period in ev.PHASES:
        q = read(OUT/f'{period}.json')
        result[period] = {k:q[k] for k in ('diagnostics','covariance')}
    result['files'] = run.hashes(OUT)
    save(OUT/'summary.json',result)
    print('complete',result['verdict']['ALT'],flush=True)


def publish(attempt):
    files,needs = ev.dependencies()
    fields = [f'{p}_{k}.parquet' for p in ev.PHASES for k in ('predictions','orders')]
    fields += [f'{p}_lock.json' for p in ev.PHASES]
    source,need = run.upstream('native_tokens',fields)
    steps = dict(preflight=['ready.json'])
    for phase in ev.PHASES:
        steps['seal_'+phase] = [f'{phase}_sealed.json',f'{phase}_allocation.parquet',f'{phase}_intents.parquet']
    for phase in ev.PHASES:
        steps['settle_'+phase] = ev.products(phase,ACCOUNTS)+[f'{phase}_decisions.parquet']
    steps['report'] = ['summary.json']
    run.launch(Path(__file__),attempt,PROTOCOL,files+source+[ROOT/'tests/test_native_account.py'],
               ev.modules(),steps,needs+[need],[])


if __name__=='__main__':
    cmd = sys.argv[1]
    if cmd=='publish':
        publish(sys.argv[2])
    elif cmd=='preflight':
        preflight()
    elif cmd.startswith('seal_'):
        p = cmd.split('_')[1]
        ev.store(p,make(p))
    elif cmd.startswith('settle_'):
        settle(cmd.split('_')[1])
    elif cmd=='report':
        report()
    else:
        raise ValueError(cmd)

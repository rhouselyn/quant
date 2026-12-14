"""Reprice locked paired tests from archived signs, per-side holdings and closing quotes."""
import argparse

import numpy as np
import pandas as pd

import check_legacy_retraining as legacy
import hybrid_portfolio as book
from run_daily_marks import market


def snap(folder, name, **kwargs):
    return pd.read_csv(legacy.checked(folder, name + '.csv'), float_precision='round_trip', **kwargs)


def locked_scores(tag, folder, phase, active):
    dates = active.index[active]
    old = snap(legacy.ARCH, phase + '_signals', dtype={'signs':str})
    prior = legacy.load(legacy.checked(legacy.ARCH, 'summary.json'))
    days, = [a['dates'] for a in prior['signals']['phases'] if a['phase']==phase]
    assert dates.equals(pd.DatetimeIndex(days))
    if tag=='root_pairs':
        new = snap(folder, phase + '_scores')
        assert (len(new)==156 and not new.duplicated(['slot','family','init']).any()
                and dates.equals(pd.DatetimeIndex(legacy.load(legacy.checked(folder,'frozen.json'))[phase]['dates'])))
        details = snap(folder, 'comparisons')
        reference = details[details.weeks.isin([153] if phase=='validation' else [295,255])].copy()
        slots = ('selected','last')
        groups = ('fresh','paired')
    else:
        raw = snap(folder, phase + '_raw', parse_dates=['date'])
        assert dates.equals(pd.DatetimeIndex(raw.date))
        reference = snap(folder, phase + '_pairs').assign(slot='selected')
        slots,groups = ('selected',), ('fresh',)
    matrices = {}
    for slot in slots:
        for group in groups:
            oldset = old[old.slot.eq(slot)&old.group.eq(group)].sort_values('init')
            assert oldset.init.tolist()==list(range(1,40))
            z = np.stack([np.fromstring(s,sep=',') for s in oldset.logits])
            assert [a.tobytes().hex() for a in np.packbits(z>0.,axis=1)]==oldset.signs.tolist()
            if tag=='root_pairs':
                subset = new[new.slot.eq(slot)&new.family.eq(group)].sort_values('init')
                assert subset.init.tolist()==list(range(1,40))
                q = np.stack([np.fromstring(s,sep=',') for s in subset.signals])
                np.testing.assert_array_equal((q<=0.).sum(1),subset.short)
            else:
                q = raw[[f'g{i}' for i in range(1,40)]].to_numpy().T
            for model,values in [('old',z),('new',q)]:
                assert np.isfinite(values).all() and values.shape==(39,len(dates))
                signs = np.zeros((39,len(active)),bool)
                signs[:,active.to_numpy()] = values>0.
                matrices[slot,group,model] = signs
    return reference,matrices


def reprice(tape, rows, quotes, signs, fee, rate):
    """Replay the union of consecutive positions. Mark intraperiod NAV from open and close."""
    calendar,boundaries,opening,closing = quotes
    previous = {}
    curve = [np.ones(len(signs))]
    net = np.empty(signs.shape,float)
    end = {}
    grouped = {d:g for d,g in rows.groupby('date')}
    for j,date in enumerate(tape.dates):
        first,stop = boundaries[j:j+2]
        start = calendar[first] + pd.Timedelta(hours=9,minutes=30)
        assert start == tape.schedule.entry_at.iloc[j].tz_localize(None)
        daily = np.zeros((stop-first,len(signs)))
        current = {}
        gain = np.zeros(len(signs))
        interest = np.zeros(len(signs))
        elapsed = ((calendar[first:stop] + pd.Timedelta(hours=15)-start).total_seconds().to_numpy()/86400.)
        for stock in grouped[date].itertuples() if date in grouped else ():
            long = stock.side==1
            if not (stock.long_entry if long else stock.short_entry):
                continue
            pnl = stock.long_r if long else stock.short_r
            pnl = pnl if np.isfinite(pnl) else 0.
            idx = tape.names.get_loc(stock.symbol)
            price = opening[first,idx]
            sign = stock.side
            held = stock.equal*(signs[:,j]==long)
            if np.isfinite(price):
                last = price
                for k,tick in enumerate(closing[first:stop,idx]):
                    if np.isfinite(tick):
                        last = tick
                    daily[k] += held*sign*(last/price-1.)
            key = stock.symbol,sign
            assert key not in current and (long or stock.short_ok)
            current[key] = (held,pnl)
            gain += sign*held*pnl
            if not long:
                interest += held*rate/365.
        fee_total = sum((np.abs(current.get(k,(0.,))[0]-previous.get(k,0.))
                         for k in sorted(set(previous)|set(current))),np.zeros(len(signs)))*fee/1.e4
        net[:,j] = gain-fee_total-tape.days[j]*interest
        opening_value = curve[-1]
        curve.extend(opening_value*(1.+daily-fee_total-elapsed[:,None]*interest))
        curve.append(opening_value*(1.+net[:,j]))
        end[j+1] = len(curve)
        previous = {k:h*(1.+ret)/(1.+net[:,j]) for k,(h,ret) in current.items()}
    nav = np.array(curve)
    assert np.isfinite(nav).all() and np.min(nav)>0.
    losses = 1.-nav/np.maximum.accumulate(nav,axis=0)
    return net,{n:losses[:i].max(0) for n,i in end.items() if n in (153,255,295)}


def audit(tag,folder,phase):
    roster,active = book.roster(phase)
    reference,matrices = locked_scores(tag, folder, phase, active)
    tape = book.Tape(pd.read_parquet(book.frame_path(phase)),active.index)
    quotes = market(tape)
    used = roster[roster.date.isin(active.index[active])]
    raw = tape.raw[['date','symbol','long_r','short_r','long_entry','short_entry','short_ok']]
    rows = used[['date','symbol','side','equal']].merge(raw,on=['date','symbol'],validate='m:1')
    assert len(rows)==int(active.sum())*30
    signs = np.vstack(list(matrices.values()))
    slot_names = sorted({k[0] for k in matrices})
    idx = reference.set_index(['slot','weeks','fee','init'],verify_integrity=True).sort_index()
    ends = [153] if phase=='validation' else [255,295]
    assert len(reference)==39*len(slot_names)*2*len(ends)
    # Every distinct direction sequence receives another weekly replay with the reference engine.
    unique,inverse = np.unique(signs,axis=0,return_inverse=True)
    inverse = np.asarray(inverse).ravel()
    targets = [tape.dense(book.orders(roster,book.decision('sanity',active,z))) for z in (0.,1.)]
    errors = []
    details = []
    for fee,rate in ((10,.0835),(30,.12)):
        net,dd = reprice(tape,rows,quotes,signs,fee,rate)
        compare = np.vstack([tape.replay(np.where(z[:,None,None],targets[1],targets[0]),fee,rate).net
                             for z in unique])
        errors.append(float(np.abs(compare[inverse]-net).max()))
        for n in ends:
            days = (tape.schedule.exit_at.iloc[n-1]-tape.schedule.entry_at.iloc[0]).total_seconds()/86400.
            data = legacy.observations(net[:,:n],days)
            data['mark'] = dd[n]
            groups = {}
            for j,(slot,group,model) in enumerate(matrices):
                g = idx.loc[(slot,n,fee)]
                assert g.index.tolist()==list(range(1,40))
                name = ('shuffled_' if group=='paired' else '') + model
                for field,v in data.items():
                    q = v[39*j:39*(j+1)]
                    errors.append(float(np.abs(q-g[name+'_'+field].to_numpy()).max()))
                    groups[slot,name,field] = q
            for slot in slot_names:
                g = idx.loc[(slot,n,fee)]
                def measure(a,b):
                    return groups[slot,a,b]
                within = np.ones(39,dtype=bool)
                np.testing.assert_array_equal((matrices[slot,'fresh','old'][:,:n]!=
                                               matrices[slot,'fresh','new'][:,:n]).sum(1),g.changes)
                for col,field,unit,limit in [('annual_pp','cagr',100.,1.),('bp','bp',1.,1.),
                                            ('sharpe','sharpe',1.,.03),('week_saved_pp','dd',-100.,1.),
                                            ('mark_saved_pp','mark',-100.,1.)]:
                    delta = unit*(measure('new',field)-measure('old',field))
                    errors.append(float(np.abs(delta-g[col].to_numpy()).max()))
                    within &= delta>=-limit-1.e-10
                np.testing.assert_array_equal(within,g.within)
                if tag=='root_pairs':
                    for m,model in [('root','new'),('bce','old')]:
                        gain = measure(model,'bp')-measure('shuffled_'+model,'bp')
                        errors.append(float(np.abs(gain-g[m+'_gain'].to_numpy()).max()))
                details.append(g.reset_index().assign(weeks=n,fee=fee,slot=slot))
    assert np.isfinite(errors).all() and max(errors)<1.e-9, max(errors)
    print(phase,'net values',signs.size*2,'unique books',len(unique),'max error',max(errors),flush=True)
    return pd.concat(details,ignore_index=True)


def main(tag):
    folder = legacy.ROOT/'docs/evidence'/('20261214_'+tag)
    summary = legacy.load(legacy.checked(folder,'summary.json'))
    table = pd.concat([audit(tag,folder,p) for p in ('validation','test')],ignore_index=True)
    for slot,df in table.groupby('slot'):
        stats = summary['results'][slot] if tag=='root_pairs' else {}
        q = stats.get('substitution') or summary['heads']['paired']
        shared = set(range(1,40))
        conditions = []
        success = {'root':[],'bce':[]}
        for n,t in df.groupby('weeks'):
            pair = q['periods'][str(n)]
            winners = set(t.groupby('init').within.all().loc[lambda x:x].index)
            shared &= winners
            assert sorted(winners)==pair['same']
            flag = len(winners)>=26
            for f,u in t.groupby('fee'):
                for m,pct in [('q05',5),('median',50),('q95',95)]:
                    for k,val in pair['groups'][str(f)][m].items():
                        assert abs(np.percentile(u[k],pct)-val)<1.e-9
                med = u[['annual_pp','bp','sharpe','week_saved_pp','mark_saved_pp']].median().to_numpy()
                flag &= bool(np.all(med+1.e-10>=[-1.,-1.,-.03,-1.,-1.]))
            assert flag==pair['stable']
            conditions.append(flag)
            if stats:
                for model in success:
                    score = model+'_gain'
                    w = stats[model]['windows'][str(n)]
                    positive = t.groupby('init')[score].min().loc[lambda a:a>1.e-10].index.tolist()
                    assert positive==w['wins']
                    median = t.groupby('fee')[score].median()
                    for f,z in median.items():
                        assert abs(w['distribution'][str(f)]['med']-z)<1.e-9
                    success[model].append(len(positive)>=26 and bool((median>0.).all()))
                    assert w['passed']==success[model][-1]
        assert sorted(shared)==q['all_windows'] and all(conditions)==q['stable']
        if stats:
            assert all(all(v)==stats[k]['passed'] for k,v in success.items())
        print(tag,slot,len(df),'rows, aligned',len(shared),'stable',all(conditions),flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('study',choices=('paired_heads','root_pairs'))
    main(cli.parse_args().study)

"""Synchronized, standardized sensitivity bands. All screens use the same locked accounts."""
import hashlib
import numpy as np
import pandas as pd

import hybrid_path_risk as risk

FIELDS = ('annual_pp','bp','sharpe','dd_saved_pp','mark_saved_pp')
SCALE = np.array([100.,1.,1.,-100.,-100.])
BASE = '混合基准'
TIERS = ('10','30')
N = (295,153,255,302)


def eligible(a):
    if a['n'] not in N:
        return 'outside'
    if a['dependency']=='事后参照':
        return 'post'
    if not all(a['v'][f].get('net') for f in TIERS):
        return 'no_ledger'
    if a['name']==BASE:
        return 'base'
    return 'priced' if all(a['v'][f].get('mark_net') for f in TIERS) else 'weekly'


def elapsed(data):
    day = pd.DatetimeIndex(data['clock'])
    assert day.is_unique and day.is_monotonic_increasing
    assert ((day.hour==15)&(day.minute==0)|(day.hour==9)&(day.minute==30)).all()
    exits = np.flatnonzero(day.hour==9)+1
    assert exits[-1]==len(day) and len(exits)==len(data['dates'])
    openers = pd.DatetimeIndex([data['first'],*day[exits-1]])
    assert openers[0]<day[0] and openers[0].hour==9
    durations = (openers[1:]-openers[:-1]).total_seconds().to_numpy()/86400
    assert (durations>0).all()
    return exits,durations


def parse(v,ends,days):
    q = np.asarray(v['net'],float)
    assert len(q)==len(days) and np.isfinite(q).all() and (q>-1).all()
    obs = risk.pairs.statistics(q[None,:],days[None,:])[0]
    np.testing.assert_allclose(obs,[v[k] for k in risk.pairs.BASIC],rtol=0.,atol=1.e-6)
    parts = None
    if v.get('mark_net') is not None:
        r = np.array(v['mark_net'],float)
        assert len(r)==ends[-1] and np.isfinite(r).all() and (r>-1).all()
        units = [np.r_[1.,np.cumprod(1.+s)] for s in np.split(r,ends[:-1])]
        parts = risk.collapse(units)
        np.testing.assert_allclose(parts[:,2],1.+q,rtol=0.,atol=1.e-9)
        # Three independent path reconstructions include actual close order, not just endpoints.
        idx = np.vstack([np.arange(len(days)),risk.pairs.blocks(len(days),8)[:2]])
        slow = []
        for row in idx:
            log_path = np.r_[0.,np.log1p(np.concatenate([r[0 if i==0 else ends[i-1]:ends[i]] for i in row])).cumsum()]
            slow.append(-np.expm1((log_path-np.maximum.accumulate(log_path)).min()))
        np.testing.assert_allclose(risk.rollup(parts,idx),slow,rtol=0.,atol=1.e-9)
        np.testing.assert_allclose(slow[0],v['mark'],rtol=0.,atol=1.e-6)
        obs = np.r_[obs,slow[0]]
    else:
        assert v.get('mark') is None
    identity = hashlib.sha256(q.tobytes()+(parts.tobytes() if parts is not None else b'')).hexdigest()
    return np.asarray(obs),q,parts,identity


def distribution(info,idx,durations):
    _,net,parts,_ = info
    y = risk.pairs.statistics(net[idx],durations)
    if parts is not None:
        y = np.column_stack([y,risk.rollup(parts,idx)])
        assert (y[:,4]>=y[:,3]-1.e-9).all()
    return y


def limits(observed,draws,is_bp):
    sample = np.asarray(draws,float)
    center = np.asarray(observed,float)
    is_bp = np.asarray(is_bp,bool)
    assert sample.ndim==2 and len(center)==len(sample)==len(is_bp)
    assert np.isfinite(sample).all() and np.isfinite(center).all()
    sd = sample.std(1,ddof=1)
    valid = sd>1.e-8
    width = np.abs(sample-center[:,None])/np.where(valid,sd,1.)[:,None]
    q = np.quantile(sample,[.025,.975],axis=1)
    values = dict(point_lower=q[0],point_upper=q[1],sd=sd,constant=~valid)
    for label,which in [('bp',valid&is_bp),('all',valid)]:
        if not which.any():
            continue
        largest = width[which].max(0)
        critical = float(np.quantile(largest,.95))
        assert np.isfinite(critical) and critical>0.
        values[label+'_c'] = np.where(which,critical,np.nan)
        values[label+'_lower'] = np.where(which,center-critical*sd,np.nan)
        values[label+'_upper'] = np.where(which,center+critical*sd,np.nan)
    return pd.DataFrame(values)


def sample(data,length,progress=False):
    ends,days = elapsed(data)
    idx = risk.pairs.blocks(len(days),length)
    durations = days[idx]
    a = data['rows']
    base, = [v for v in a if v['name']==BASE]
    rows,draws = [],[]
    benchmark = {f:parse(base['v'][f],ends,days) for f in TIERS}
    sim = {f:distribution(benchmark[f],idx,durations) for f in TIERS}
    for j,record in enumerate(a):
        if record['name']==BASE:
            continue
        extracted = []
        by_name = []
        for fee in TIERS:
            v = record['v'][fee]
            info = parse(v,ends,days)
            m = len(info[0])
            obs = (info[0]-benchmark[fee][0][:m])*SCALE[:m]
            joint = (distribution(info,idx,durations)-sim[fee][:,:m])*SCALE[:m]
            extracted.append(joint)
            for i in range(m):
                by_name.append(dict(name=record['name'],source=record['source'],arm=record['arm'],
                           dependency=record['dependency'],fee=int(fee),stat=FIELDS[i],value=float(obs[i]),
                           fingerprint=info[3],weeks=len(days),length=length))
                draws.append(joint[:,i])
        agree = np.column_stack(extracted)
        assert agree.shape in ((5000,8),(5000,10))
        for row in by_name:
            row['joint'] = float((agree>1.e-10).all(1).mean())
            row['components'] = agree.shape[1]
        rows.extend(by_name)
        if progress and j%10==0:
            print('checked',len(days),length,j+1,'of',len(a),flush=True)
    table = pd.DataFrame(rows)
    res = limits(table.value,draws,table.stat.eq('bp'))
    return pd.concat([table,res],axis=1)


def count(frame):
    assert frame[['name','fee','stat']].duplicated().sum()==0
    bp = frame[frame.stat.eq('bp')]
    assert bp.groupby('name').size().eq(2).all()
    all5 = frame[frame.components.eq(10)]
    assert all5.groupby('name').size().eq(10).all()
    def pass_list(d,field):
        return sorted(name for name,g in d.groupby('name') if (g[field]>1.e-10).all())
    def both(k):
        return pass_list(frame[frame.stat.eq(k)],'all_lower')
    return dict(accounts=len(bp)//2,complete=len(all5)//10,tests=len(frame),constant=int(frame.constant.sum()),
                unique_bp=bp.fingerprint.nunique(),bp_c=float(bp.bp_c.max()),all_c=float(frame.all_c.max()),
                positive=pass_list(bp,'value'),bp_alone=pass_list(bp,'point_lower'),
                bp_family=pass_list(bp,'bp_lower'),all_positive=pass_list(all5,'value'),
                full=pass_list(all5,'all_lower'),fields={k:both(k) for k in FIELDS})

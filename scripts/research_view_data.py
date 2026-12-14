"""Compact, verified drill-downs for directional diagnostics and past-performance rotation."""
import csv
from datetime import datetime
import io
import json
import math
from pathlib import Path

import numpy as np
from policy_view_data import checked

DOC = Path(__file__).resolve().parents[1]/'docs'


def archive(tag):
    folder = DOC/'evidence'/('20261214_'+tag)
    if (DOC/('research_20261214_'+tag+'_results.md')).is_file() and (folder/'archive.json').is_file():
        return checked(folder)


def table(read,name):
    return list(csv.DictReader(io.StringIO(read(name+'.csv'))))


def member_history(labels):
    """Independent replay of availability times, rank weights and the resulting account choices."""
    read = archive('root_steps')
    if not read:
        return
    summary = json.loads(read('summary.json'))
    keys = ('FLAT','W1','W4','W5','M1')
    actual = {}
    ledgers = {}
    all_dates = []
    for phase in ('validation','test'):
        n = 153 if phase=='validation' else 295
        members = table(read,phase+'_members')
        assert len(members)==n
        for r in members:
            day = datetime.fromisoformat(r['decision'])
            exit = datetime.fromisoformat(r['exit'])
            ready = datetime.fromisoformat(r['ready'])
            assert day.date().isoformat()==r['date'] and day<exit
            assert ready==max(exit.replace(hour=18,minute=0,second=0,microsecond=0),datetime.fromisoformat(r['published']))
            if r['active']=='True':
                all_dates.append((n,day,ready,r))
        for row in table(read,phase+'_scenarios'):
            key = row['date'],row['arm']
            assert key not in actual
            actual[key] = row
        for row in table(read,phase+'_weekly'):
            if row['fee']=='10':
                key = row['date'],row['arm']
                assert key not in ledgers
                ledgers[key] = row
    assert len(all_dates)==435
    net,z = (np.array([json.loads(t[3][k]) for t in all_dates]) for k in ('shadow','scores'))
    assert net.shape==z.shape==(435,300) and np.isfinite(net).all() and np.isfinite(z).all()
    assert (net>-1.).all()
    first = all_dates[0][1]
    changes = {(k,n):0 for n in (153,295) for k in keys}
    days = []
    for i,(n,now,ready,r) in enumerate(all_dates):
        date = r['date']
        matured = [j for j,(_,_,stamp,_) in enumerate(all_dates[:i]) if stamp<now]
        assert i==0 or now>all_dates[i-1][1] and ready>=all_dates[i-1][2]
        month = now.replace(day=1,hour=0,minute=0,second=0,microsecond=0)
        prior = month.replace(year=month.year-int(month.month==1),month=(month.month-2)%12+1)
        active = {}
        for k in (keys if n==153 else summary['selected']):
            row = actual.pop((date,k))
            same = ledgers[date,k]
            use = []
            if k.startswith('W'):
                width = int(k[1:])
                if len(matured)>=width:
                    use = matured[-width:]
            elif k=='M1' and first<=prior:
                use = [j for j in matured if prior<=all_dates[j][2]<month]
            assert int(row['n'])==len(use)
            if use:
                assert datetime.fromisoformat(row['latest'])==all_dates[use[-1]][2]
                assert datetime.fromisoformat(row['earliest'])==all_dates[use[0]][2]
                # Midranks via cumulative tie counts, independent of the trading implementation.
                values = np.round(np.log1p(net[use]).sum(0),12)
                unique,idx,counts = np.unique(values,return_inverse=True,return_counts=True)
                units = 300+(2*counts.cumsum()-counts)[idx]
            else:
                assert not row['earliest'] and not row['latest']
                units = np.full(300,600)
            w = units/180000.
            assert units.sum()==180000 and min(units)>300 and max(units)<900
            np.testing.assert_allclose(w,json.loads(row['weights']),atol=1.e-15,rtol=0.)
            score = float(w@z[i])
            assert abs(score-float(row['score']))<1.e-12
            assert (score>0)==(row['main_long']=='True')
            assert abs(float(same['long_target'])-float(r['up' if score>0 else 'down']))<1.e-12
            flat = ledgers[date,'FLAT']
            changed = abs(float(same['long_target'])-float(flat['long_target']))>1.e-12
            changes[k,n] += int(changed)
            active[k] = dict(z=score,h=float(row['hedge']),w=units.tolist() if use else [],idx=use,
                        changed=changed,effective=float(row['effective']),step=float(row['mean_step']),
                        delta=(float(same['net'])-float(flat['net']))*1.e4,
                        vsSplit=(float(same['net'])-float(ledgers[date,'SPLIT']['net']))*1.e4)
        days.append(dict(date=date,n=n,ready=ready.isoformat(),time=now.isoformat(),votes=active,
                         scores=np.rint(z[i]*1.e9).astype('int64').tolist(),
                         net=np.rint(net[i]*1.e10).astype('int64').tolist()))
    assert not actual
    for phase,n in (('validation',153),('test',295)):
        for k,v in summary[phase+'_diagnostics'].items():
            assert changes[k,n]==v['effects']['FLAT']['10']['changed']
    return dict(labels={k:labels[k] for k in keys},days=days)


def decision_book(names):
    """Cross-check the seven rules against fixed and continuous signed weekly accounts."""
    kit,flow = archive('pair_kit'),archive('flow_supply')
    if not kit or not flow:
        return
    variants = ('SPLIT','PULSE','UNION','DEPTH','JACK','PLAIN6','FLOWSP')
    out = dict(arms={k:names[k] for k in variants},days=[])
    for p,count in [('validation',153),('continuous',302)]:
        week = {}
        inputs = ([('plain_guard',('BASE','SPLIT','PULSE','UNION','DEPTH')),
                   ('fragile_root',('JACK',)),('lite_guard',('PLAIN6',))] if p=='validation' else
                  [('plain_extension',('BASE','SPLIT','UNION','DEPTH')),('dual_extension',('XBOTH',)),
                   ('jack_extension',('JACK',)),('lite_extension',('PLAIN6',))])
        inputs.append(('liquid_six' if p=='validation' else 'flow_extension',('FLOWSP',)))
        for tag,arms in inputs:
            source = archive(tag)
            for g in table(source,p+'_weekly'):
                if g['arm'] in arms:
                    name = 'PULSE' if g['arm']=='XBOTH' else g['arm']
                    key = g['date'],name,g['fee']
                    assert key not in week
                    week[key] = g
        groups = {}
        for line in table(archive('name_supply'),p+'_screens'):
            d,key = line['date'],line['symbol']
            assert line['through']<=d and key not in groups.get(d,{})
            flags = [line[k]=='True' for k in ('LIQUID','THIN','COOL','HOT')]
            assert flags[0]!=flags[1] and flags[2]!=flags[3]
            groups.setdefault(d,{})[key] = [flags[0],flags[2],line['p6']=='True']
        raw = table(kit,p+'_panel')
        tilt = table(flow,p+'_panel')
        assert len(tilt)==len(raw)
        assert len(raw)==count and len(week)==count*2*(len(variants)+1)
        flipped = 0
        for i,r in enumerate(raw):
            date,active = r['date'],r['active']=='True'
            qr = tilt[i]
            assert qr['date']==date and qr['active']==r['active']
            assert active==(count==302 or i>=13) and date<='2026-11-27'
            assert float(r['shock_error'])<=1.e-12 and float(r['head_error'])<=1.e-10
            row = dict(date=date,active=active,n=(295 if count==302 and i<295 else count),i=i,fees={})
            if active:
                up,z,k = r['main_long']=='True',float(r['score']),int(float(r['flips']))
                heads,risk,top,long,short = [json.loads(r[x]) for x in ('heads','risk','top','long','short')]
                assert risk['through']<=date and (z>0)==up and 0<=k<=50
                assert len(long)==20 and 10<=len(short)<=20 and len(top)==5
                for a in (long,short):
                    assert min(a.values())>0. and abs(math.fsum(a.values())-1)<1.e-10
                assert [(h['seed'],h['step']) for h in heads]==[(42,100),(43,14),(44,81)]
                for h in heads:
                    assert abs(h['long']+h['short']+h['bias']-h['score'])<1.e-12
                assert abs(sum(h['score'] for h in heads)/3-z)<1.e-12
                assert all(abs(t['difference']+t['score_without']-z)<1.e-12 and
                           t['flip']==((t['score_without']>0)!=up) for t in top)
                assert risk['opposed']==(risk['slow_signed']<0)
                h = risk['protect']
                assert h['JACK']==(max(h['SPLIT'],min(.25,k/50.)) if risk['opposed'] else h['SPLIT'])
                six,short6 = json.loads(r['lite_risk']),json.loads(r['lite_short'])
                assert len(short6)==10 and all(q==.1 for q in short6.values())
                assert set(short6)<=set(short) and six['through']==risk['through']
                assert six['slow_signed']==risk['slow_signed'] and six['opposed']==risk['opposed']
                pulse6 = min(six[a]['hedge'] for a in ('five','twenty'))
                depth6 = float(r['lite_depth'])
                assert abs(six['protect']['PLAIN6']-(pulse6+depth6)*.5)<1.e-12
                h = {**h,**six['protect']}
                flags = groups.pop(date)
                assert set(flags)==set(short) and {s for s,(_,_,is6) in flags.items() if is6}==set(short6)
                assert all(sum(flags[s][j] for s in short6)==5 for j in (0,1))
                flowrisk,basket,ranks = [json.loads(qr[k]) for k in ('risk','short','order')]
                assert abs(float(qr['score'])-z)<=1.e-10 and qr['main_long']==r['main_long']
                assert flowrisk['through']==risk['through'] and int(float(qr['flips']))==k
                assert set(basket)==set(short6) and all(v==(.12 if flags[s][0] else .08) for s,v in basket.items())
                assert [x['symbol'] for x in ranks]==[x['symbol'] for x in sorted(ranks,key=lambda x:(-x['median'],x['symbol']))]
                assert {v['symbol']:v['weight'] for v in ranks}==basket
                h.update(flowrisk['protect'])
                assert h['FLOWSP']==.5*(flowrisk['pulse']+flowrisk['depth'])==float(qr['hedge'])
                row.update(flowRisk=flowrisk,flowShort=basket,amounts={v['symbol']:v['median'] for v in ranks})
                row.update(sixRisk=six,sixShort=short6,sixDepth=depth6,locate={s:v[:2] for s,v in flags.items()})
                pulse = min(risk[a]['hedge'] for a in ('five','twenty'))
                assert h['PULSE']==pulse and h['SPLIT']==(pulse+h['DEPTH'])*.5
                assert h['UNION']==max(pulse,h['DEPTH'])
                assert all(0.<=q<=.25 for q in h.values())
                row.update(up=up,z=z,k=k,heads=heads,r=risk,top=top,long=long,short=short)
                flipped += int(k>0)
            for arm in ['BASE',*variants]:
                results = []
                for fee in ('10','30'):
                    g = week.pop((date,arm,fee))
                    mix = 0. if not active or arm=='BASE' else h[arm]
                    target = (1.-mix if up else mix) if active else 0.
                    assert abs(float(g['long_target'])-target)<1.e-12
                    assert abs(float(g['short_target'])+target-float(active))<1.e-12
                    value = [float(g[key]) for key in ('net','gross_ret','trading_cost','borrow_cost','turnover',
                                                         'long_w','short_w')]
                    assert abs(value[0]-value[1]+value[2]+value[3])<1.e-12
                    assert abs(value[2]-value[4]*int(fee)/1.e4)<1.e-12
                    assert abs(value[3]-value[6]*float(g['borrow_days'])*(.0835 if fee=='10' else .12)/365.)<1.e-12
                    results.append([round(v,12) for v in value])
                    row.update(entry=g['entry_at'][:10],exit=g['exit_at'][:10])
                row['fees'][arm] = results
            out['days'].append(row)
        assert not groups and not week and flipped==(8 if p=='validation' else 44)
    assert len(set(d['date'] for d in out['days']))==455
    return out


def attribution():
    """Contribution by side and timing, independently recomputed from paired weekly statistics."""
    get = archive('sleeve_attribution')
    if not get:
        return
    info = json.loads(get('summary.json'))
    assert info['rows']==5616 and len(info['results'])==20
    measured = table(get,'changes')
    sides = table(get,'sides')
    assert len(measured)==9360 and len(sides)==936
    def index(r):
        return r['slot'],int(r['weeks']),int(r['fee']),int(r['init'])
    diff = {(r['pair'],*index(r)):r for r in measured}
    legs = {(r['side'],*index(r)):r for r in sides}
    assert len(legs)==len(sides) and len(diff)==len(measured)
    data = {}
    for key in ('selected','last'):
        windows = {}
        for n in (153,295,255):
            rows = []
            for name,pair in [('尾损调权','L-U'),('空侧限额','T-U'),('两者合用','B-U'),('SPLIT 对不保护','SPLIT-B'),
                              ('SPLIT 对等量','SPLIT-MATCH_SPLIT'),('SPLIT 对等权','SPLIT-U')]:
                row = dict(label=name,values={})
                passes = []
                for fee in (10,30):
                    def entry(d,i):
                        return d,key,n,fee,i
                    members = range(1,40)
                    fields = ('bp','annual_pp','sharpe','week_saved_pp','mark_saved_pp')
                    x = np.array([[float(diff[entry(pair,i)][k]) for k in fields] for i in members])
                    assert np.isfinite(x).all()
                    passes.append(x>1.e-10)
                    row['values'][fee] = np.median(x,axis=0).tolist()
                keep = np.logical_and(*passes)
                row['wins'] = [int(keep[:,0].sum()),int(keep[:,2:].all(1).sum()),int(keep.all(1).sum())]
                rows.append(row)
            totals = {}
            for fee in (10,30):
                bank = np.array([[float(legs[(leg,key,n,fee,i)]['bp']) for leg in ('long','short')] for i in range(1,40)])
                target = [float(diff[('B-U',key,n,fee,i)]['bp']) for i in range(1,40)]
                np.testing.assert_allclose(bank.sum(1),target,rtol=0.,atol=1.e-10)
                totals[fee] = np.median(bank,axis=0).tolist()
            windows[n] = dict(rows=rows,split=totals)
        data[key] = windows
    return data


def synchronized_dates():
    get = archive('paired_dates')
    if not get:
        return
    summary = json.loads(get('summary.json'))['results']
    data = {}
    ledgers = {p:table(get,p+'_weekly') for p in ('validation','test')}
    for r in table(get,'bands'):
        n,key,fee,length = int(r['weeks']),r['key'],r['fee'],r['length']
        weekly = ledgers['validation' if n==153 else 'test']
        v = np.array([float(x[key]) for x in weekly if x['fee']==fee][:n])
        assert len(v)==n and r['constant']=='False'
        np.testing.assert_allclose([v.mean(),np.sort(v)[:-10].mean()],[float(r['point']),float(r['trim10'])],
                                   atol=1.e-10,rtol=0)
        code = f'{n}-{key}-{fee}-{length}'
        assert code not in data
        data[code] = [float(r[k]) for k in ('point','point_lower','point_upper','all_lower','all_upper','trim10','worst_year')]
    assert len(data)==144
    for k,d in summary.items():
        values = [v for key,v in data.items() if key.split('-')[1]==k]
        assert len(values)==18 and sum(v[3]>=-1. and v[4]<=1. for v in values)==d['equivalent']
        assert sum(v[3]>=-1. for v in values)==d['noninferior']
    return dict(bands=data,results=summary)


def robustness():
    pairs = archive('root_pairs')
    if not pairs:
        return
    q = json.loads(pairs('summary.json'))
    crossed = {}
    for tag in ('seed_cross','root_cross'):
        get = archive(tag)
        if get:
            a = json.loads(get('summary.json'))['heads']
            for name,method in a['arms'].items():
                d = a['diagnosis'][name]
                assert all(len(w['valid'])<=5 for w in d['windows'].values())
                crossed[method] = dict(d=d,s={**a['decomposition']['validation'][name],
                                               **a['decomposition']['test'][name]},paired=a.get('within_pair'))
    many = archive('many_root')
    return dict(pairs=q['results'],crossed=crossed,credit=attribution(),weeks=synchronized_dates(),
                wallets=json.loads(many('summary.json'))['mechanism'] if many else None)


def timing():
    read = archive('bce_timing')
    if not read:
        return []
    d = json.loads(read('summary.json'))
    result = []
    for phase in ('validation','test'):
        sims = table(read,phase+'_null')
        assert len(sims)==10000
        for row in d[phase+'_random']['accounts']:
            k,fee = row['family'],row['fee']
            values = np.asarray([float(r[f'bp{fee}_{k}']) for r in sims])
            hi = (np.sum(values>=row['bps']-1.e-10)+1.)/10001
            np.testing.assert_allclose([hi,np.median(values),np.quantile(values,.95)],
                       [row['upper'],row['median'],row['q95']],atol=1.e-10,rtol=0)
            result.append(dict(weeks=153 if phase=='validation' else 295,fee=fee,family=k,
                low=float(np.quantile(values,.05)),delete=min(row['deleted'].values()),
                **{v:row[v] for v in ['bps','median','q95','upper','trim10']}))
    return result


def rotations(names):
    payload = dict(days=[],records={},labels={},epochs=[])
    for tag in ('head_rotation','member_rotation'):
        read = archive(tag)
        if not read:
            continue
        heads = tag=='head_rotation'
        shadow = {q['date']:q for q in table(read,'validation_shadow') if q['active']=='True'}
        assert len(shadow)==140 and list(shadow)==sorted(shadow)
        if not payload['days']:
            payload['days'] = list(shadow)
        assert list(shadow)==payload['days']
        cols = list(next(iter(shadow.values())))[6:]
        if not heads:
            assert len(cols)==25
            payload['epochs'] = cols[:15]
        rows = table(read,'validation_scenarios')
        def by_day(r):
            day,arm = r['date'],r['arm']
            decision = datetime.fromisoformat(r['decision'])
            assert r['decision']==shadow[day]['decision']
            n = int(r['n'])
            if n:
                latest = datetime.fromisoformat(r['latest'])
                first = r['earliest' if heads else 'oldest']
                assert latest<decision
                past = [s for s in shadow.values() if first<=s['ready']<=r['latest']]
                assert len(past)==n and past[-1]['ready']==r['latest']
            else:
                assert not r['latest']
                past = []
            head = [n,r['latest'][:10],r['changed']=='True' if heads else int(r['changed'])]
            if heads:
                scores = [math.fsum(math.log1p(float(v[k])) for v in past) for k in cols]
                assert all(math.isclose(float(r[f'score{s}']),v,rel_tol=0.,abs_tol=1.e-12)
                           for s,v in zip(range(42,45),scores,strict=True))
                weights = [float(r[f'w{s}']) for s in range(42,45)]
                z = [float(r[f'z{s}']) for s in range(42,45)]
                assert abs(sum(weights)-1)<1.e-12
                vote = sum(a for a,b in zip(weights,z) if b>0)
                choose = float(sum(a*b for a,b in zip(weights,z))>0.) if arm.startswith('LOG_') else vote
                assert abs(float(r['long_share'])-choose)<1.e-12
                return head+[float(r['original']),float(r['long_share']),*[round(v,9) for v in weights+z+scores]]
            weights = [float(r[k]) for k in cols]
            for start,size in ((0,3),(3,3),(6,3),(9,3),(12,3),(15,5),(20,5)):
                assert abs(sum(weights[start:start+size])-1.)<1.e-12
            return head+[int(r['side']),int(r['changed_long']),int(r['changed_short']),
                         *[round(q,8) for q in weights]]
        for row in rows:
            k = row['arm']
            label = payload['labels'].setdefault(k,names[k])
            assert label==names[k]
            store = payload['records'].setdefault(k,[])
            assert payload['days'][len(store)]==row['date']
            store.append(by_day(row))
    tilt_days(names,payload)
    assert all(len(tape)==140 for tape in payload['records'].values())
    return payload


def borrowing(records,names,tag='borrow_stress'):
    """Scenarios inherit the strategies' labels only after the full-fill record agrees."""
    read = archive(tag)
    if not read:
        return
    meta = json.loads(read('summary.json'))
    rows = table(read,'cases')
    assert len(rows)==meta['cases']==30*meta['accounts']
    payload = {}
    keys = ('cagr','bp','sharpe','dd','mark','turn','long','short','trade_bp','borrow_bp','gross_bp')
    for row in rows:
        arm,n,h,pct = row['arm'],int(row['n']),row['fee'],int(row['percent'])
        assert n in (153,295,302) and h in ('10','30') and pct in (0,25,50,75,100)
        r = records[names[arm.removeprefix('CASH_')],n]['v'][h]
        fields = {k:float(row[k]) for k in keys}
        assert abs(fields['bp']+fields['borrow_bp']+fields['trade_bp']-fields['gross_bp'])<1.e-8
        if pct==100:
            np.testing.assert_allclose([fields[k] for k in keys],[r[k] for k in keys],atol=1.e-8,rtol=0.)
        if pct==0:
            assert fields['short']==fields['borrow_bp']==0.
        if tag!='borrow_stress':
            fields.update({k:int(row[k]) for k in ('target_flips','filled_flips')})
            fields.update({k:float(row[k]) for k in ('cash','target_cash','missing20_bp')})
            fields['passive'] = [float(row['passive_'+k]) for k in ('point','lower','upper')]
        fields['tag'] = tag
        for name in ('base','own'):
            fields[name] = [float(row[name+'_'+k]) for k in ('point','lower','upper')]
        assert (arm,n,h,pct) not in payload
        payload[arm,n,h,pct] = fields
    for arm,n,h,pct in payload:
        if pct!=100:
            continue
        r = records[names[arm.removeprefix('CASH_')],n]['v'][h]
        field = 'reserve' if arm.startswith('CASH_') else 'availability'
        cases = [payload[arm,n,h,p] for p in (100,75,50,25,0)]
        if field in r:
            for old,new in zip(r[field],cases,strict=True):
                np.testing.assert_allclose([old[k] for k in keys],[new[k] for k in keys],rtol=0.,atol=1.e-8)
        r[field] = cases
        for i,v in enumerate(cases):
            if field=='reserve':
                assert v['target_flips']==0
                other = payload[arm.removeprefix('CASH_'),n,h,100-i*25]
                assert abs(v['passive'][0]-(v['bp']-other['bp']))<1.e-8
            base = payload['BASE',n,h,100-i*25]
            assert abs(v['short']-r['short']*(1-i/4.))<1.e-9
            assert abs(v['base'][0]-(v['bp']-base['bp']))<1.e-8
            assert abs(v['own'][0]-(v['bp']-r['bp']))<1.e-8


def locate_stress(records,names):
    """Only compare like restrictions. Named screens and uniform fills stay separate."""
    source,kit = archive('name_supply'),archive('pair_kit')
    if not source:
        return
    metrics = ('cagr','bp','sharpe','dd','mark','turn','long','short',
               'gross_bp','trade_bp','borrow_bp','fraction','filled_flips','missing20_bp')
    scenes = ('LIQUID','THIN','COOL','HOT')
    cases = {}
    def push(row):
        n,fee,k,arm = int(row['n']),row['fee'],row['scenario'],row['arm']
        assert n in (153,295,302) and fee in ('10','30')
        fields = {key:float(row[key]) for key in metrics}
        assert abs(fields['gross_bp']-fields['trade_bp']-fields['borrow_bp']-fields['bp'])<1.e-8
        assert 0.<=fields['fraction']<=1.+1.e-10
        for label in ('base','volume','split','lite'):
            if row.get(label+'_point'):
                fields[label] = [float(row[label+'_'+x]) for x in ('point','lower','upper')]
        assert (arm,n,fee,k) not in cases
        cases[arm,n,fee,k] = fields

    for r in table(source,'cases'):
        if r['mode']=='names':
            push(r)
    assert len(cases)==120
    if kit:
        for r in table(kit,'cases'):
            push(r)
        assert len(cases)==174
        flow = archive('flow_supply')
        if flow:
            for row in table(flow,'cases'):
                push(row)
            assert len(cases)==228
    for arm,n,fee,k in cases:
        if k!='LIQUID':
            continue
        main = records[names[arm],n]['v'][fee]
        data = [cases[arm,n,fee,x] for x in scenes]
        for x,v in zip(scenes,data,strict=True):
            base = cases['BASE',n,fee,x]
            assert abs(v['base'][0]-(v['bp']-base['bp']))<1.e-8
            if 'split' in v:
                assert abs(v['split'][0]-(v['bp']-cases['SPLIT',n,fee,x]['bp']))<1.e-8
                if arm=='PLAIN6':
                    assert abs(v['fraction']-.5)<1.e-10
                else:
                    assert arm=='FLOWSP' and abs(v['lite'][0]-(v['bp']-cases['PLAIN6',n,fee,x]['bp']))<1.e-8
                    if x in ('LIQUID','THIN'):
                        assert abs(v['fraction']-(.6 if x=='LIQUID' else .4))<1.e-10
        main['byName'] = data
        if arm in ('PLAIN6','FLOWSP'):
            fills = [cases[arm,n,fee,str(x)] for x in (100,75,50,25,0)]
            for key in metrics:
                if key in main:
                    assert abs(fills[0][key]-main[key])<1.e-8,key
            assert fills[-1]['short']==0.
            main['sixSupply'] = fills
        if arm=='XBOTH' and (names['PULSE'],n) in records:
            same = records[names['PULSE'],n]['v'][fee]
            assert all(abs(same[v]-main[v])<1.e-8 for v in ('cagr','bp','dd','mark'))
            same['byName'] = data


def family(records):
    """Only attach a historical family bound to a verified identical ledger."""
    import gzip
    import hashlib
    read = archive('family_review')
    if not read:
        return
    summary = json.loads(read('summary.json'))
    source = DOC/'evidence/20261214_family_review_source'
    buf = (source/'archive.json').read_bytes()
    assert hashlib.sha256(buf).hexdigest()==summary['source']
    hashes = json.loads(buf)['files']
    for n,windows in summary['windows'].items():
        filename = f'w{n}.json.gz'
        blob = (source/filename).read_bytes()
        assert hashlib.sha256(blob).hexdigest()==hashes[filename]
        series = json.loads(gzip.decompress(blob))
        old = {r['name']:r for r in series['rows']}
        count = windows['8']['accounts']
        assert len(old)==count+1
        def band(r,prefix):
            a,b = [r[prefix+'_'+k] for k in ('lower','upper')]
            return [float(a),float(b)] if a and b else None
        for row in table(read,f'bands_{n}_8'):
            label,tier,stat = row['name'],row['fee'],row['stat']
            obj = records[label,int(n)]
            value = obj['v'][tier]
            if 'family_all' not in value:
                frozen = old[label]['v'][tier]
                for k in ('net','mark_net'):
                    if k=='mark_net' and frozen[k] is None:
                        continue
                    np.testing.assert_allclose(frozen[k],value[k],rtol=0.,atol=2.e-10)
                value.update(family_all={},family_point={})
                obj['family_count'] = count
            assert stat not in value['family_all']
            value['family_all'][stat] = band(row,'all')
            value['family_point'][stat] = band(row,'point')
            if stat=='bp':
                value['family_bp'] = band(row,'bp')
        for label in old:
            if label=='混合基准':
                continue
            assert all(len(v['family_all']) in (4,5) for v in records[label,int(n)]['v'].values())


def paired():
    read = archive('paired_heads')
    if read:
        d = json.loads(read('summary.json'))['heads']
        return dict(method=d['method'],**d['paired'])


def training():
    read = archive('bce_retrain_null')
    if read:
        summary = json.loads(read('summary.json'))
        return {k:summary[k] for k in ['stable','same_pair_wins','rows']}

def tilt_days(names,payload):
    read = archive('member_tilt')
    if not read:
        return
    shadow = [q for q in table(read,'validation_shadow') if q['active']=='True']
    assert [s['date'] for s in shadow]==payload['days']
    rows = table(read,'validation_scenarios')
    cols = list(shadow[0])[6:]
    assert len(cols)==25
    def ratings(values):
        twice = np.array([1+2*np.sum(values<v)+np.sum(values==v) for v in values],float)
        return twice/twice.sum()
    for row in rows:
        arm = row['arm']
        style,window = arm.split('_')
        payload['labels'][arm] = names[arm]
        items = payload['records'].setdefault(arm,[])
        decision = datetime.fromisoformat(row['decision'])
        assert row['date']==payload['days'][len(items)] and row['decision']==shadow[len(items)]['decision']
        known = [s for s in shadow if datetime.fromisoformat(s['ready'])<decision]
        if window=='M1':
            start = decision.replace(month=decision.month-1 if decision.month>1 else 12,day=1,
                                     year=decision.year-int(decision.month==1),hour=0,minute=0,second=0)
            known = [q for q in known if q['ready'][:7]==start.isoformat()[:7]] if (
                datetime.fromisoformat(shadow[0]['decision'])<=start) else []
        else:
            n = int(window[1:])
            known = known[-n:] if len(known)>=n else []
        assert len(known)==int(row['n']) and row['latest']==(known[-1]['ready'] if known else '')
        values = np.asarray([[float(s[k]) for k in cols] for s in known]).reshape(-1,25)
        score = np.log1p(values).sum(0)*(1 if style=='FOLLOW' else -1)
        within = np.stack([ratings(q) for q in score[:15].reshape(5,3)])
        votes = np.r_[(within*ratings(score[15:20])[:,None]).ravel(),ratings(score[20:])]
        np.testing.assert_allclose(votes,[float(row[k]) for k in cols[:15]+cols[20:]],atol=1e-12,rtol=0)
        detail = json.loads(row['detail'])
        assert len(detail)==30
        for side,number in [(1,20),(-1,10)]:
            leg = [r for r in detail if r[1]==side]
            assert len({r[0] for r in leg})==len(leg)==number
            a,delta,b = np.asarray([r[2:] for r in leg]).T
            assert (b>0).all() and abs(a.sum()-1)<1.e-11
            np.testing.assert_allclose(b,a*(1+delta)/np.sum(a*(1+delta)),atol=1e-11,rtol=0.)
            if side==int(row['side']):
                transfer = np.abs(a-b).sum()/2.
                assert abs(transfer-float(row['transfer']))<1.e-12
                active = [[s,round(x,9),round(y,9),round(z,9)] for s,_,x,y,z in leg]
        items.append([len(known),row['latest'][:10],bool(float(row['transfer'])>1.e-12),int(row['side']),
                      float(row['transfer']),active,[round(q,9) for q in votes]])
    assert all(len(p)==140 for p in payload['records'].values())



def steps(names):
    """Rebuild every information set independently from maturity timestamps."""
    read = archive('online_steps')
    if not read:
        return None
    summary = json.loads(read('summary.json'))
    rows,arms,seen = [],{},{}
    for phase in ('validation','test'):
        if phase=='test' and not summary['selected']:
            continue
        tape = table(read,phase+'_evidence')
        assert len(tape)==(153 if phase=='validation' else 295)
        valid = [r for r in tape if r['active']=='True']
        for r in valid:
            assert r['date'] not in seen
            r['t'] = datetime.fromisoformat(r['decision'])
            r['after'] = datetime.fromisoformat(r['ready'])
            assert r['after']>=datetime.fromisoformat(r['published'])
            assert r['after']>=datetime.fromisoformat(r['exit']).replace(hour=18,minute=0,second=0)
            r['p'] = np.array(json.loads(r['probabilities']))
            assert r['p'].shape==(300,) and np.min(r['p'])>=0 and np.max(r['p'])<=1
            assert float(r['winner'])==float(float(r['gap'])>0)
            seen[r['date']] = len(rows)
            rows.append(r)
        forecasts = np.array([r['p'] for r in rows])
        outcomes = np.array([float(r['winner']) for r in rows])
        for r in table(read,phase+'_scenarios'):
            k = r['arm']
            i = seen[r['date']]
            decision = datetime.fromisoformat(r['decision'])
            assert rows[i]['t']==decision
            known = [j for j,q in enumerate(rows) if q['after']<decision]
            if k=='AVG':
                known = []
            elif k=='M1':
                m = decision.year*12+decision.month-1
                start = rows[0]['t']
                known = [j for j in known if rows[j]['after'].year*12+rows[j]['after'].month==m
                         and start.year*12+start.month<m]
            elif k!='PREFIX':
                width = int(k[1:])
                known = known[-width:] if len(known)>=width else []
            assert len(known)==int(r['n']) and (not known or max(known)<i)
            if known:
                assert datetime.fromisoformat(r['latest'])==rows[known[-1]]['after']
                assert datetime.fromisoformat(r['earliest'])==rows[known[0]]['after']
            else:
                assert not r['latest'] and not r['earliest']
            values = ((forecasts[known]-outcomes[known,None])**2).sum(0)
            weight = np.exp(-2*values)
            weight /= math.fsum(weight)
            np.testing.assert_allclose(weight,json.loads(r['weights']),rtol=0.,atol=1.e-12)
            value = float(r['probability'])
            assert abs(value-math.fsum(weight*forecasts[i]))<1.e-12
            assert (value>.5)==(r['choose_long']=='True')
            neff = 1./np.sum(weight**2)
            assert abs(neff-float(r['effective']))<1.e-9
            for j,col in enumerate(weight.reshape(3,100)):
                assert abs(col.sum()-float(r['w'+str(j+42)]))<1.e-12
                assert abs(col@np.arange(1,101)/col.sum()-float(r['step'+str(j+42)]))<1.e-9
            arms.setdefault(k,[]).append(dict(day=r['date'],n=153 if phase=='validation' else 295,
                   count=len(known),latest=r['latest'][:10],value=value,effective=neff,
                   w=np.rint(weight*1.e8).astype(int).tolist()))
    return dict(arms=arms,labels={k:names[k] for k in arms},
         predictions={r['date']:np.rint(r['p']*1.e8).astype(int).tolist() for r in rows})


def transfers():
    read = archive('bce_transfer')
    if not read:
        return []
    result = []
    for r in json.loads(read('summary.json'))['rows']:
        a = r['accuracy']['all']
        q = r['account']
        values = [q[k]['bp'] for k in ('common','long_residual','short_residual','borrow','turnover','net')]
        assert abs(sum(values[:-1])-values[-1])<1.e-8
        result.append(dict(fee=r['fee'],n=r['weeks'],active=a['n'],agree=a['proxy_agree'],
            long=a['long_shared'],short=a['short_shared'],components=values,ci=q['common']['ci']['8'],
            quality=[[k,m,rec['hit'],rec['balanced'],rec['weighted'],rec['correct_short'],rec['brier']]
                     for k in ('proxy','old_exec','real') for m,rec in a[k].items()]))
    return result


def replacement(names,matched):
    pieces = [x for x in (_replacement(matched,'matched_loss','matched_explanation'),
                          _replacement(names,'brier_switch','head_explanation')) if x]
    if not pieces:
        return None
    return {key:({k:v for p in pieces for k,v in p[key].items()} if key in ('labels','arms','source')
                 else [x for p in pieces for x in p[key]]) for key in pieces[0]}


def _replacement(names,study,explanation):
    read,transfer = archive(study),archive('bce_transfer')
    if not read or not transfer:
        return None
    explain = DOC/'evidence'/('20261214_'+explanation)
    hashes = json.loads((explain/'archive.json').read_text('utf8'))
    import hashlib
    def source(key):
        b = (explain/key).read_bytes()
        assert hashlib.sha256(b).hexdigest()==hashes[key]
        return b.decode('utf-8-sig')
    rows = table(source,'head_contributions')
    summary = json.loads(read('summary.json'))
    saved = {r['date']:r['longs'].split('|')+r['shorts'].split('|') for r in table(transfer,'baskets')}
    entry = {(q['date'],q['arm']):q for p in ('validation','test')
             if p=='validation' or summary['selected'] for q in table(read,p+'_scenarios')}
    old = {r['date']:int(float(r['d'])) for p in ('validation','test') for r in table(transfer,p+'_components')
           if r['fee']=='10' and r['active']=='True'}
    assert len(old)==435
    result = {}
    for r in rows:
        arm,day = r['arm'],r['date']
        q = entry.pop((day,arm))
        obs = [float(q[k]) for k in ('long','short','bias','score')]
        scores = [float(q['score_'+str(seed)]) for seed in (42,43,44)]
        terms = json.loads(r['inputs'])
        ref = float(r['reference'])
        assert len(terms)==50 and abs(sum(terms)+ref-float(r['score']))<3.e-9
        assert abs(sum(obs[:3])-obs[3])<1.e-6 and abs(sum(scores)/3.-obs[3])<1.e-6
        target = set(r['targets'].split('|'))
        assert len(target)==(20 if obs[-1]>0 else 10)
        result.setdefault(arm,[]).append(dict(day=day,n=153 if r['phase']=='validation' else 295,
               score=obs,seeds=scores,reference=ref,terms=[round(v,10) for v in terms],
               basket=saved[day],trade=sorted(target),old=old[day]))
    assert not entry
    return dict(arms=result,source={k:study for k in result},labels={k:names[k] for k in result},
                compatible=summary['compatible'],selected=summary['selected'],improved=summary['improved'])


"""Check uploaded CSV paths independently from input panels, NumPy and replay code."""
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]/'docs/evidence'


def folder(batch):
    stamp = '20261214_' if batch in ('risk_rebuild','member_rotation','bce_timing','next_value','head_rotation','angular_head','brier_switch','member_tilt','risk_release','repeated_loss','online_steps','brier_portfolio','linear_margin','matched_loss','roster_stability','matched_portfolio','candidate_extension','close_ledger','paired_heads','downside_contribution','seed_cross','vote_guard','path_guard','sync_guard','plain_guard','dual_extension','dual_close','plain_extension','plain_close','jack_extension','jack_close','root_steps','many_root','root_cross','fragile_root','range_vote','range_extension','range_close','convex_head','fresh_pool','lite_guard','cash_cover','walk_head','direct_legs','path_average','label_link','liquid_six','lite_extension','lite_close','flow_extension','flow_close') else '20261213_'
    return ROOT/(stamp+batch)


def locked(batch, name):
    f = folder(batch)
    manifest = json.loads((f/'archive.json').read_text('utf8'))
    data = (f/name).read_bytes()
    assert hashlib.sha256(data).hexdigest()==manifest[name]
    return data.decode('utf-8-sig')


def ledger(batch, name):
    return list(csv.DictReader(locked(batch, name+'.csv').splitlines()))


def measure(path, field):
    top = 0.
    worst = -1.
    for i,line in enumerate(path):
        value = float(line[field])
        assert value>0
        if value>top:
            top,previous = value,line['time']
        loss = (top-value)/top
        if loss>worst:
            worst,peak,trough,high = loss,previous,i,top
    at = lambda t: datetime.fromisoformat(t)
    rec = next((at(row['time']) for row in path[trough+1:] if float(row[field])>=high),None)
    return worst,(at(peak),at(path[trough]['time']),rec)


def verify(batch='daily_marks'):
    summary = json.loads(locked(batch,'summary.json'))
    paths = summary['paths']
    original_sizes = {'daily_marks':96,'candidate_paths':68}
    if batch in original_sizes:
        assert len(paths)==original_sizes[batch]
    else:
        expected = {(phase,r['arm'],r['fee'],adverse,r['period'])
                    for phase in (('continuous',) if batch in ('policy_rebuild','risk_rebuild','candidate_extension','close_ledger','dual_extension','dual_close','plain_extension','plain_close','jack_extension','jack_close','range_extension','range_close','lite_extension','lite_close','flow_extension','flow_close') else ('validation','test'))
                    for r in summary.get(phase+'_metrics',[])
                    if r['period']=='all' or (phase!='validation' and r['period']=='early') for adverse in (False,True)}
        actual = {(r['phase'],r['arm'],r['fee'],r['stress'],r['period']) for r in paths}
        assert expected and expected==actual
    alt = dict(BOUND='net_hedge',REAL='additive_weights',TRACE='additive_weights',
               BLEND='mean_policy',ENCODED='market_state')
    originals = {}
    errors = []
    cases = set()
    for v in paths:
        phase,arm,fee,stress,period = [v[k] for k in ['phase','arm','fee','stress','period']]
        cases.add((phase,arm,fee,stress,period))
        col,net = ('nav_missing20','net_missing20') if stress else ('nav','net')
        a = ledger(batch,f'{phase}_{arm}_{fee}')
        source = alt.get(arm,'sleeve_factorial') if batch in original_sizes else batch
        if (source,phase) not in originals:
            originals[source,phase] = ledger(source,phase+'_weekly')
        if period=='early':
            a = [q for q in a if q['date']<'2026-01-01']
        assert a[0]['node']=='start' and float(a[0][col])==1. and a[-1]['node']=='week'
        assert all(x['time']<y['time'] for x,y in zip(a,a[1:]))
        w = [q for q in a if q['node']!='close']
        c = [q for q in a if q['node']!='week']+[a[-1]]
        events = [q for q in originals[source,phase] if q['arm']==arm and int(q['fee'])==fee
                  and (period=='all' or q['date']<'2026-01-01')]
        assert len(c)-2==v['closes'] and len(w)-1==len(events)==v['weeks']
        wealth = 1.
        for weekly,line in zip(events,w[1:]):
            assert line['date']==weekly['date'] and line['time']==weekly['exit_at']
            wealth *= 1.+float(weekly[net])
            errors.append(abs(wealth-float(line[col])))
        for name,frame in [('week_dd',w),('close_dd',c),('dd',a)]:
            risk,bounds = measure(frame,col)
            errors.append(abs(risk-v[name]))
        assert bounds==tuple(datetime.fromisoformat(v[k]) if v[k] else None for k in ('peak','trough','recovery'))
        if bounds[2]:
            errors.append(abs((bounds[2]-bounds[1]).total_seconds()/86400-v['days_to_recover']))
    assert len(cases)==len(paths) and max(errors)<1e-10
    print('recomputed',len(cases),'path statistics, max error',max(errors))


if __name__=='__main__':
    verify()
    for name in ('candidate_paths','stress_budget','joint_budget','equity_guard','policy_rebuild','regret_hedge','downside_guard','year_panel','net_exposure','risk_rebuild','member_rotation','bce_timing','next_value','head_rotation','angular_head','brier_switch','member_tilt','risk_release','repeated_loss','online_steps','brier_portfolio','linear_margin','matched_loss','roster_stability','matched_portfolio','candidate_extension','close_ledger','paired_heads','downside_contribution','seed_cross','vote_guard','path_guard','sync_guard','plain_guard','dual_extension','dual_close','plain_extension','plain_close','jack_extension','jack_close','root_steps','many_root','root_cross','fragile_root','range_vote','range_extension','range_close','convex_head','fresh_pool','lite_guard','cash_cover','walk_head','direct_legs','path_average','label_link','liquid_six','lite_extension','lite_close','flow_extension','flow_close'):
        if (folder(name)/'archive.json').is_file():
            verify(name)

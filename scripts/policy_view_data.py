"""Validate the downloadable policy examples and build a compact inspection payload."""
import csv
import hashlib
import json
import math
from pathlib import Path

from hybrid_decision import Observation, replay
import risk_decision

DOC = Path(__file__).resolve().parents[1]/'docs'
BASE = DOC/'evidence/20261213_policy_rebuild'
RISK = DOC/'evidence/20261214_risk_rebuild'


def checked(folder):
    hashes = json.loads((folder/'archive.json').read_text('utf8'))
    def read(name):
        payload = (folder/name).read_bytes()
        assert hashlib.sha256(payload).hexdigest()==hashes[name]
        return payload.decode('utf-8-sig')
    read('receipts.json')
    return read


def accept(payload,phase,read,n,policies,results):
    records = list(csv.DictReader(read(phase+'_decisions.csv').splitlines()))
    ref = {(r['date'],r['arm']):r for r in records}
    assert len(records)==len(ref)==n*len(policies)
    for decision in results:
        day,arm = decision.date,decision.policy
        assert arm in policies and arm not in payload['day'][day]['policy']
        r = ref.pop((day,arm))
        raw = json.loads(r['orders'])
        target = {(k,s):v for k,s,v in raw}
        assert len(raw)==len(target) and target.keys()==decision.orders.keys()
        assert all(abs(target[k]-v)<1.e-12 for k,v in decision.orders.items())
        for k,v in decision.facts.items():
            if isinstance(v,(float,int)) and not isinstance(v,bool):
                assert math.isclose(float(r[k]),v,abs_tol=1.e-12,rel_tol=0.)
            elif v is not None and k in r:
                assert str(v)==r[k],(day,arm,k,v,r[k])
        facts = {k:round(v,11) if isinstance(v,float) else v for k,v in decision.facts.items()}
        payload['day'][day]['policy'][arm] = facts
    assert not ref


def cost_table(payload,read,policies):
    for r in csv.DictReader(read('friction.csv').splitlines()):
        if r['arm'] not in policies:
            continue
        key = '|'.join(r[k] for k in ['weeks','arm','fee'])
        rule = payload['cost'].setdefault(key,{})
        for name in ('threshold','growth_threshold'):
            if name in r:
                value = float(r[name]) if r[name] else None
                assert rule.setdefault(name,value)==value
        assert r['extra'] not in rule
        rule[r['extra']] = {k:float(r[k]) for k in ('solo_cagr','both_cagr','solo_bp','both_bp')}


def examples():
    if not (BASE/'archive.json').exists() or not (DOC/'research_20261213_policy_rebuild_results.md').exists():
        return None
    read = checked(BASE)
    augment = (RISK/'archive.json').exists() and (DOC/'research_20261214_risk_rebuild_results.md').exists()
    if augment:
        more = checked(RISK)
        selected = json.loads(more('summary.json'))['selected']
    summary = json.loads(read('summary.json'))
    payload = dict(day={},cost={})
    requested = summary['selected']
    for phase in ['validation','continuous']:
        obs = [Observation(**json.loads(line)) for line in read(phase+'_observations.jsonl').splitlines()]
        for t in obs:
            assert t.date<='2026-11-27' and t.date not in payload['day']
            payload['day'][t.date] = dict(primary=t.old_long if t.active else None,
                p6=t.p6,t2=t.t2,weights=t.b0,policy={})
        accept(payload,phase,read,len(obs),requested,replay(obs,requested))
        if augment:
            shocks = risk_decision.inputs(csv.DictReader(more(phase+'_shocks.csv').splitlines()))
            accept(payload,phase,more,len(obs),selected,risk_decision.replay(obs,shocks,selected))
    cost_table(payload,read,requested)
    if augment:
        cost_table(payload,more,selected)
    return payload

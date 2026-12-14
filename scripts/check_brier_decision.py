"""Verify every extra decision against the archived tensor, explanation, and exact target holdings."""
import argparse
import csv
import hashlib
import io
import json

import numpy as np
import pandas as pd
import torch

import brier_decision as d

DEST = d.EVIDENCE/'20261214_head_explanation'


def audit(matched=False):
    folder = d.MATCHED if matched else d.STUDY
    summary = json.loads(d.locked(folder,'summary.json'))
    manifest = json.loads(d.locked(folder,'manifest.json'))
    run = d.ROOT/'outputs'/('matched_loss_v1' if matched else 'brier_switch_v1')/manifest['attempt']
    roster = {row['date']:row for row in csv.DictReader(d.locked(d.TRANSFER,'baskets.csv').splitlines())}
    assert len(roster)==435
    def loaded(p,name):
        assert d.sha(p)==summary['files'][name]
        return pd.read_parquet(p)
    records = []
    error = recon = 0.
    counts = {}
    total = 0
    for phase in ('validation','test'):
        arms = (d.OTHER if matched else d.ARMS) if phase=='validation' else summary['selected']
        if not arms:
            assert phase=='test' and not (run/'test_scenarios.parquet').exists()
            continue
        inputs = ('validation' if phase=='validation' else 'continuous')+'_observations.jsonl'
        calendar = {r['date']:(list(r['b0']),r['p6']) for r in
            map(json.loads,d.locked(d.POLICIES,inputs).splitlines()) if r['active'] and r['date']<='2026-10-09'}
        source = {}
        for seed in d.MEMBERS:
            p = (d.ROOT/f'outputs/direction_head_v1/a001/val_{seed}.pt' if phase=='validation' else
                 d.ROOT/f'outputs/bce_old_roster_vectors_v1/old_s{seed}_data.npz')
            assert d.sha(p)==manifest['files'][str(p)]
            if phase=='validation':
                x = torch.load(p,map_location='cpu',weights_only=True).numpy()
            else:
                with np.load(p,allow_pickle=False) as o:
                    x = o['hx']
            assert x.shape==(len(calendar),50,129)
            source[f'x{seed}'] = x
        expected = list(csv.DictReader(d.locked(folder,phase+'_scenarios.csv').splitlines()))
        name = phase+'_intents.parquet'
        intents = loaded(run/name,name)
        name = phase+'_allocation.parquet'
        alloc = loaded(run/name,name)
        assert len(expected)==len(calendar)*len(arms)
        for arm in arms:
            fits = d.read_models(arm)
            plan = alloc[alloc.arm==arm].set_index('date')
            assert len(plan)==(153 if phase=='validation' else 295)
            orders = {(dt.strftime('%Y-%m-%d')):{(v.symbol,v.side):v.target for v in g.itertuples(index=False)}
                      for dt,g in intents[(intents.arm==arm)&(intents.target>0)].groupby('date')}
            assert list(orders)==list(calendar)
            cash = plan[~plan.index.isin(pd.to_datetime(list(calendar)))]
            assert len(cash)==(13 if phase=='validation' else 0) and (cash[['long_target','short_target']]==0.).all().all()
            rows = [q for q in expected if q['arm']==arm]
            assert [q['date'] for q in rows]==list(calendar)
            counts[phase+'_'+arm] = len(rows)
            for i,q in enumerate(rows):
                day = q['date']
                symbols = roster[day]['longs'].split('|')+roster[day]['shorts'].split('|')
                data = {k:v[i] for k,v in source.items()}
                b0,p6 = calendar[day]
                result = d.explain(fits,dict(**data,symbols=symbols,b0=b0,p6=p6))
                long = result['choose_long']
                assert long==(q['choose_long']=='True')
                assert plan.loc[day,'long_target']==float(long) and plan.loc[day,'short_target']==1.-float(long)
                new = {(r['symbol'],r['side']):r['weight'] for r in result['orders']}
                assert new==orders[day]
                total += len(new)
                for k in ('score','long','short','bias'):
                    for head in result['heads']:
                        error = max(error,abs(head[k]-float(q[f"{k}_{head['seed']}"])))
                        recon = max(recon,head['reconstruction_error'])
                    error = max(error,abs(float(q[k])-result[k]))
                assert error<4.e-6 and recon<1.e-9
                # Keep compressed, per-input contributions. Store long ranks then short ranks.
                terms = {v['symbol']:v['contribution'] for v in result['tokens']}
                assert len(terms)==50
                records.append(dict(date=day,phase=phase,arm=arm,reference=result['reference'],score=result['score'],
                        inputs=json.dumps([terms[s] for s in symbols],separators=(',',':'),allow_nan=False),
                        targets='|'.join(sorted(s for s,side in new)),side=1 if long else -1))
    print('registered active decisions',counts,'stock targets',total,'max inference error',error,
          'max input attribution residual',recon,flush=True)
    return records,dict(checked=counts,target_count=total,inference_error=error,attribution_error=recon)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--matched',action='store_true')
    args = parser.parse_args()
    dest = d.EVIDENCE/'20261214_matched_explanation' if args.matched else DEST
    records,details = audit(args.matched)
    stream = io.StringIO()
    writer = csv.DictWriter(stream,fieldnames=list(records[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(records)
    raw = stream.getvalue().encode('utf-8-sig')
    data = {'head_contributions.csv':raw,'check.json':json.dumps(details,indent=2).encode()}
    hashes = {k:hashlib.sha256(v).hexdigest() for k,v in data.items()}
    data['archive.json'] = json.dumps(hashes,indent=2,sort_keys=True).encode()
    if not args.check:
        dest.mkdir(exist_ok=True)
    for name,content in data.items():
        p = dest/name
        if args.check or p.exists():
            assert p.read_bytes()==content,name
        else:
            temp = p.with_suffix('.tmp')
            temp.write_bytes(content)
            temp.replace(p)


if __name__=='__main__':
    main()
